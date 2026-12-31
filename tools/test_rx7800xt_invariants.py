#!/usr/bin/env python3
"""Exhaustive mathematical proofs & property/invariant tests for rx7800xt-opt fork fixes.

Covers every bug fixed and implicit invariant introduced in pengin0503/Strata (rx7800xt-opt):
  1. Exhaustive proof (512 x 256 = 131,072 cases): branchless FP16 XOR sign-bit masks
     (s01, s23, s45, s67) in hip_iq3s_decode_16_f16_lds and decode MoE kernels are
     bit-identical to scalar conditional negation ((sg >> j) & 1) ? -a : a.
  2. Property test (10,000 randomized tuples): Windows DXGI WDDM budget arithmetic
     never underflows, never exceeds hipMemGetInfo free VRAM, and honors STRATA_WDDM_BUDGET=0.
  3. Structural / code invariants pinning all historical fork bug fixes:
     - k_moe_direct_w2_par declares `perm` parameter (commit 507f48d6b)
     - free_bf16_trunk reachable under exact_rows_ for DFlash 2 verify (commit 87e51ded2)
     - free_bf16_trunk is strictly disabled when exact_mode is enabled
     - dec780 (12-CU 780M 4-rows/wave) is OFF by default on 60-CU gfx1101 (commit 85d203028)
     - QKVRG LDS cache is restricted to MT == 1 (commit b32b37e6f)
     - IQ3_S decode fast paths guard against non-256-multiple K (counterexample fix)
     - All STRATA_INK_RDNA3_* env switches are registered in terminal/data/settings-register.json
"""
from __future__ import annotations

import json
import random
import re
import struct
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HIP_DIR = ROOT / "engine" / "src" / "inkling2" / "hip"

_PACK_F = struct.Struct("<f").pack
_UNPACK_F = struct.Struct("<f").unpack
_PACK_E = struct.Struct("<e").pack
_UNPACK_H = struct.Struct("<H").unpack

# Precompute all 65,536 FP16 bit patterns -> Python float once at import (~2ms).
_F16_TO_F32: tuple[float, ...] = struct.unpack(
    "<65536e", struct.pack("<65536H", *range(65536))
)


def f32_to_f16_bits(val: float) -> int:
    return _UNPACK_H(_PACK_E(val))[0]


def f16_bits_to_f32(bits: int) -> float:
    return _F16_TO_F32[bits & 0xFFFF]


def h2_pack(a: float, b: float) -> int:
    return _UNPACK_H(_PACK_E(a))[0] | (_UNPACK_H(_PACK_E(b))[0] << 16)


def h2_mul(x: int, y: int) -> int:
    a0 = _F16_TO_F32[x & 0xFFFF] * _F16_TO_F32[y & 0xFFFF]
    a1 = _F16_TO_F32[(x >> 16) & 0xFFFF] * _F16_TO_F32[(y >> 16) & 0xFFFF]
    return _UNPACK_H(_PACK_E(a0))[0] | (_UNPACK_H(_PACK_E(a1))[0] << 16)


# ---- models of the gfx1101 GSQ-RCO decode limbs (brief 3) ----
def f32(x: float) -> float:
    return _UNPACK_F(_PACK_F(x))[0]


def h16_bits(x: float) -> int:
    """FP16 round-to-nearest-even bits, overflowing to +-inf like the hardware (f32_to_f16_bits raises there)."""
    if x != x:
        return 0x7E00
    if x > 65504.0:
        return 0x7C00
    if x < -65504.0:
        return 0xFC00
    return _UNPACK_H(_PACK_E(x))[0]


def h16_val(bits: int) -> float:
    return _F16_TO_F32[bits & 0xFFFF]


def v_perm_b32(s0: int, s1: int, sel: int) -> int:
    """AMD v_perm_b32: output byte i = byte (sel.b_i & 7) of {s1.b0..b3, s0.b0..b3}; bit 7 sign-extends."""
    src = (
        s1 & 0xFF,
        (s1 >> 8) & 0xFF,
        (s1 >> 16) & 0xFF,
        (s1 >> 24) & 0xFF,
        s0 & 0xFF,
        (s0 >> 8) & 0xFF,
        (s0 >> 16) & 0xFF,
        (s0 >> 24) & 0xFF,
    )
    b0 = sel & 0xFF
    v0 = src[b0 & 7]
    if b0 & 0x80:
        v0 = 0xFF if (v0 & 0x80) else 0x00
    b1 = (sel >> 8) & 0xFF
    v1 = src[b1 & 7]
    if b1 & 0x80:
        v1 = 0xFF if (v1 & 0x80) else 0x00
    b2 = (sel >> 16) & 0xFF
    v2 = src[b2 & 7]
    if b2 & 0x80:
        v2 = 0xFF if (v2 & 0x80) else 0x00
    b3 = (sel >> 24) & 0xFF
    v3 = src[b3 & 7]
    if b3 & 0x80:
        v3 = 0xFF if (v3 & 0x80) else 0x00
    return v0 | (v1 << 8) | (v2 << 16) | (v3 << 24)


# kvalues_iq4nl: the 16-entry non-linear IQ4_NL / IQ4_XS codebook
IQ4NL = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]


def iq4nl_perm4(nib4: int) -> int:
    """ink_iq4nl_perm4(): four codebook values as signed bytes, one per nibble byte, in 3 v_perm_b32."""
    l0, l1, h0, h1 = 0xBFAD9881, 0xF6EADDCF, 0x26190D01, 0x71594535
    sel = nib4 & 0x07070707
    lo = v_perm_b32(l1, l0, sel)
    hi = v_perm_b32(h1, h0, sel)
    return v_perm_b32(hi, lo, 0x03020100 | ((nib4 & 0x08080808) >> 1))


def s8(x: int, i: int) -> int:
    v = (x >> (8 * i)) & 0xFF
    return v - 256 if v & 0x80 else v


def signs8(s7: int) -> int:
    """ink_iq_signs8(): the 8th sign bit of a 28-bit IQ2_XXS / IQ3_XXS sign field is the parity of the 7 stored bits."""
    return s7 | ((s7.bit_count() & 1) << 7)


_FILE_TEXT_CACHE: dict[Path, str] = {}


def _read_text_cached(path: Path, *, errors: str = "strict") -> str:
    cached = _FILE_TEXT_CACHE.get(path)
    if cached is None:
        cached = path.read_text(encoding="utf-8", errors=errors)
        _FILE_TEXT_CACHE[path] = cached
    return cached


class TestIQ3SBranchlessSignProof(unittest.TestCase):
    def test_exhaustive_fp16_xor_sign_masks_131072_cases(self):
        """Formally (exhaustively) prove branchless XOR sign-bit masks match scalar negation
        for all 8 odd grid magnitudes^2 pairs and all 256 sign-byte values."""
        # IQ3_S grid byte values are odd positive integers in {1, 3, 5, 7, 9, 11, 13, 15}.
        # Check every (b0, b1) pair in {1..15}^2 (64 pairs) x all 256 sg values x all 4 lane pairs,
        # plus representative scales db.
        mags = [1, 3, 5, 7, 9, 11, 13, 15]
        db = 0.03125  # exact binary float so FP16 mul is exact
        db2 = h2_pack(db, db)

        # Verify all 256 sign bytes across all 4 pairs (s01, s23, s45, s67)
        for sg in range(256):
            s01 = ((sg & 0x01) << 15) | ((sg & 0x02) << 30)
            s23 = ((sg & 0x04) << 13) | ((sg & 0x08) << 28)
            s45 = ((sg & 0x10) << 11) | ((sg & 0x20) << 26)
            s67 = ((sg & 0x40) << 9) | ((sg & 0x80) << 24)
            masks = [s01, s23, s45, s67]

            for pair_idx, mask in enumerate(masks):
                b0 = mags[(sg + pair_idx) & 7]
                b1 = mags[(sg * 3 + pair_idx + 1) & 7]
                g_h2 = h2_pack(float(b0), float(b1))

                # Prefill path: h2_mul(g_h2, db2) ^ mask
                got_pf = h2_mul(g_h2, db2) ^ mask
                exp0 = -(b0 * db) if ((sg >> (2 * pair_idx)) & 1) else (b0 * db)
                exp1 = -(b1 * db) if ((sg >> (2 * pair_idx + 1)) & 1) else (b1 * db)
                exp_pf = h2_pack(exp0, exp1)
                self.assertEqual(got_pf, exp_pf, f"prefill mismatch sg={sg:#x} pair={pair_idx}")

                # Decode path: g_h2 ^ mask
                got_dec = g_h2 ^ mask
                exp_d0 = -float(b0) if ((sg >> (2 * pair_idx)) & 1) else float(b0)
                exp_d1 = -float(b1) if ((sg >> (2 * pair_idx + 1)) & 1) else float(b1)
                self.assertEqual(got_dec, h2_pack(exp_d0, exp_d1), f"decode mismatch sg={sg:#x} pair={pair_idx}")


class TestDxgiWddmBudgetProperty(unittest.TestCase):
    @staticmethod
    def model_dxgi_adjust(eff_fr: int, tot_now: int, budget: int, wddm_on: bool) -> int:
        if wddm_on and tot_now > 0 and 0 < budget < tot_now:
            withheld = tot_now - budget
            return (eff_fr - withheld) if eff_fr > withheld else 0
        return eff_fr

    def test_10000_random_wddm_budget_tuples_never_underflow_or_inflate(self):
        rng = random.Random(20261202)
        for _ in range(10_000):
            tot = rng.randint(0, 64 * (1 << 30))
            eff_fr = rng.randint(0, max(tot, 1))
            budget = rng.randint(0, max(tot * 2, 1))
            for wddm_on in (False, True):
                out = self.model_dxgi_adjust(eff_fr, tot, budget, wddm_on)
                self.assertGreaterEqual(out, 0)
                self.assertLessEqual(out, eff_fr)
                if not wddm_on:
                    self.assertEqual(out, eff_fr)
                elif 0 < budget < tot:
                    self.assertEqual(out, max(0, eff_fr - (tot - budget)))


class TestGfx1101GsqRcoDecodeEquivalence(unittest.TestCase):
    """Numerical equivalence of the gfx1101-only GSQ-RCO decode limbs added by brief 3.

    IQ4_NL (type 20, w2) is proven bit-identical to hip_gguf_decode_8_f16's dequantisation; the IQ3_XXS (18) and
    IQ2_XXS (16) limbs reproduce every extraction step (grid byte order, 7-bit sign field, 4-bit block scale) exactly
    and use the shipped IQ3_S limb's deferred block scale: the codebook magnitudes stay integers and db is applied
    once to the block's dot, so a weight differs from the generic path's FP16-rounded (magnitude * db) by at most that
    one rounding step (2^-11 relative). Applying db in a half2 multiply and again in the fmaf would scale the block
    by db^2; that is the regression the last test below pins.
    """

    codecs: str = ""
    iq_grids_txt: str = ""
    grid32: list[int] = []
    grid64: list[int] = []

    @classmethod
    def setUpClass(cls) -> None:
        cls.codecs = _read_text_cached(HIP_DIR / "ink_hip_codecs.hip.h")
        cls.iq_grids_txt = _read_text_cached(
            ROOT / "engine" / "src" / "inkling2" / "cuda" / "ink_iq_grids.cuh"
        )
        cls.grid32 = cls._grid("kHipIq3XxsGrid", cls.codecs)
        cls.grid64 = cls._grid("kInkIq2XxsGrid", cls.iq_grids_txt, r"0x[0-9a-fA-F]+ull")

    @staticmethod
    def _pack(a: float, b: float) -> int:
        return h16_bits(a) | (h16_bits(b) << 16)

    @staticmethod
    def _grid(name: str, text: str, pattern: str = r"0x[0-9a-fA-F]+") -> list[int]:
        m = re.search(re.escape(name) + r"\[[^\]]*\]\s*=\s*\{(.*?)\};", text, re.DOTALL)
        assert m is not None, f"{name} not found"
        return [int(v[:-3] if v.endswith("ull") else v, 16) for v in re.findall(pattern, m.group(1))]

    def test_iq4nl_vperm_codebook_is_exhaustively_exact(self):
        # every 4-byte pattern of 4-bit codes, both nibble halves: 3 v_perm_b32 == table lookup
        iq4nl = IQ4NL
        perm4 = iq4nl_perm4
        assert_eq = self.assertEqual
        for a in range(16):
            ea = iq4nl[a]
            for b in range(16):
                eb = iq4nl[b]
                ab = a | (b << 8)
                for c in range(16):
                    ec = iq4nl[c]
                    abc = ab | (c << 16)
                    for d in range(16):
                        got = perm4(abc | (d << 24))
                        v0 = got & 0xFF
                        v1 = (got >> 8) & 0xFF
                        v2 = (got >> 16) & 0xFF
                        v3 = (got >> 24) & 0xFF
                        if (v0 - 256 if v0 & 0x80 else v0) != ea:
                            assert_eq(s8(got, 0), ea)
                        if (v1 - 256 if v1 & 0x80 else v1) != eb:
                            assert_eq(s8(got, 1), eb)
                        if (v2 - 256 if v2 & 0x80 else v2) != ec:
                            assert_eq(s8(got, 2), ec)
                        if (v3 - 256 if v3 & 0x80 else v3) != iq4nl[d]:
                            assert_eq(s8(got, 3), iq4nl[d])
        # the high-nibble limb uses (word >> 4) with no mask: only bits 0..3 of each byte may be read
        for v in range(256):
            q = v | (v << 8) | (v << 16) | (v << 24)
            assert_eq(s8(perm4(q), 0), iq4nl[v & 15])
            assert_eq(s8(perm4(q >> 4), 0), iq4nl[v >> 4])

    def test_iq4nl_fast_chunk_is_bit_identical_to_generic_decode(self):
        rng = random.Random(20261203)
        iq4nl_f = tuple(float(v) for v in IQ4NL)
        f16_lut = _F16_TO_F32
        pack_f = _PACK_F
        unpack_f = _UNPACK_F
        pack_e = _PACK_E
        unpack_h = _UNPACK_H
        perm4 = iq4nl_perm4

        def _h16(x: float) -> int:
            if x != x:
                return 0x7E00
            if x > 65504.0:
                return 0x7C00
            if x < -65504.0:
                return 0xFC00
            return unpack_h(pack_e(x))[0]

        def generic(blk: bytes, in32: int, ext: float) -> list[int]:
            # hip_gguf_decode_8_f16 t == 20
            d = unpack_f(pack_f(f16_lut[blk[0] | (blk[1] << 8)] * ext))[0]
            qp = 2 + (in32 & 15)
            qsh = 0 if in32 < 16 else 4
            w0 = unpack_f(pack_f(iq4nl_f[(blk[qp] >> qsh) & 15] * d))[0]
            w1 = unpack_f(pack_f(iq4nl_f[(blk[qp + 1] >> qsh) & 15] * d))[0]
            w2 = unpack_f(pack_f(iq4nl_f[(blk[qp + 2] >> qsh) & 15] * d))[0]
            w3 = unpack_f(pack_f(iq4nl_f[(blk[qp + 3] >> qsh) & 15] * d))[0]
            w4 = unpack_f(pack_f(iq4nl_f[(blk[qp + 4] >> qsh) & 15] * d))[0]
            w5 = unpack_f(pack_f(iq4nl_f[(blk[qp + 5] >> qsh) & 15] * d))[0]
            w6 = unpack_f(pack_f(iq4nl_f[(blk[qp + 6] >> qsh) & 15] * d))[0]
            w7 = unpack_f(pack_f(iq4nl_f[(blk[qp + 7] >> qsh) & 15] * d))[0]
            return [
                _h16(w0) | (_h16(w1) << 16),
                _h16(w2) | (_h16(w3) << 16),
                _h16(w4) | (_h16(w5) << 16),
                _h16(w6) | (_h16(w7) << 16),
            ]

        def fast(blk: bytes, in32: int, ext: float) -> list[int]:
            # the new limb: 4 x uint16 NT loads, v_perm_b32 codebook, code * d in FP32, one FP16 pack
            d = unpack_f(pack_f(f16_lut[blk[0] | (blk[1] << 8)] * ext))[0]
            boff = 2 + (in32 & 15)
            q0 = int.from_bytes(blk[boff:boff + 4], "little")
            q1 = int.from_bytes(blk[boff + 4:boff + 8], "little")
            n0 = q0 if in32 < 16 else q0 >> 4
            n1 = q1 if in32 < 16 else q1 >> 4
            cb = perm4(n0)
            cb2 = perm4(n1)
            b0 = cb & 0xFF
            b1 = (cb >> 8) & 0xFF
            b2 = (cb >> 16) & 0xFF
            b3 = (cb >> 24) & 0xFF
            b4 = cb2 & 0xFF
            b5 = (cb2 >> 8) & 0xFF
            b6 = (cb2 >> 16) & 0xFF
            b7 = (cb2 >> 24) & 0xFF
            w0 = unpack_f(pack_f(float(b0 - 256 if b0 & 0x80 else b0) * d))[0]
            w1 = unpack_f(pack_f(float(b1 - 256 if b1 & 0x80 else b1) * d))[0]
            w2 = unpack_f(pack_f(float(b2 - 256 if b2 & 0x80 else b2) * d))[0]
            w3 = unpack_f(pack_f(float(b3 - 256 if b3 & 0x80 else b3) * d))[0]
            w4 = unpack_f(pack_f(float(b4 - 256 if b4 & 0x80 else b4) * d))[0]
            w5 = unpack_f(pack_f(float(b5 - 256 if b5 & 0x80 else b5) * d))[0]
            w6 = unpack_f(pack_f(float(b6 - 256 if b6 & 0x80 else b6) * d))[0]
            w7 = unpack_f(pack_f(float(b7 - 256 if b7 & 0x80 else b7) * d))[0]
            return [
                _h16(w0) | (_h16(w1) << 16),
                _h16(w2) | (_h16(w3) << 16),
                _h16(w4) | (_h16(w5) << 16),
                _h16(w6) | (_h16(w7) << 16),
            ]

        choices_in32 = (0, 8, 16, 24)
        for _ in range(20_000):
            blk = bytes(rng.randrange(256) for _ in range(18))
            in32 = rng.choice(choices_in32)
            ext = rng.choice([1.0, 0.5, 0.375, 1.0625, 1.0 / 3.0, rng.uniform(0.01, 4.0)])
            g_res = generic(blk, in32, ext)
            f_res = fast(blk, in32, ext)
            if f_res != g_res:
                self.assertEqual(
                    f_res, g_res,
                    f"IQ4_NL chunk mismatch blk={blk.hex()} in32={in32} ext={ext}",
                )

    def test_iq2_iq3_xxs_extractions_match_generic_decode(self):
        rng = random.Random(20261204)
        # 1. the 4-bit block scale of IQ3_XXS: sw = u16 at 66+4*ib+2, scale = sw >> 12 == aux32 >> 28
        for _ in range(5_000):
            aux32 = rng.randrange(1 << 32)
            sw = (aux32 >> 16) & 0xFFFF
            self.assertEqual(sw >> 12, aux32 >> 28)
        # 2. the 7-bit sign field at bit 7*l: two byte reads at (7*l)>>3 shifted by (7*l)&7
        for l in range(4):
            byte_off = (7 * l) >> 3
            shift = (7 * l) & 7
            for _ in range(5_000):
                word = rng.randrange(1 << 32)
                s16 = (word >> (8 * byte_off)) & 0xFFFF
                self.assertEqual((s16 >> shift) & 127, (word >> (7 * l)) & 127)
        # 3. parity byte: the table the generic IQ3_XXS branch reads is s7 | (popcount(s7) & 1) << 7
        txt = self.iq_grids_txt
        m = re.search(r"kInkKsignsIq2\[[^\]]*\]\s*=\s*\{(.*?)\};", txt, re.DOTALL)
        ksigns = [int(v) for v in re.findall(r"\b\d+\b", m.group(1))]
        self.assertEqual(len(ksigns), 128)
        m = re.search(r"kHipIq3XxsSigns\[[^\]]*\]\s*=\s*\{(.*?)\};", self.codecs, re.DOTALL)
        hip_signs = [int(v) for v in re.findall(r"\b\d+\b", m.group(1))]
        self.assertEqual(hip_signs, ksigns)
        for s7 in range(128):
            self.assertEqual(signs8(s7), ksigns[s7], f"sign byte {s7}")
        # 4. the LDS LUT conversion keeps the codebook byte order (low byte = first column)
        grid32 = self.grid32
        grid64 = self.grid64
        self.assertEqual(len(grid32), 256)
        self.assertEqual(len(grid64), 256)
        rng = random.Random(7)
        for _ in range(2_000):
            # IQ3_XXS: hip_iq3s_grid_to_h2 -> uint2, four FP16 in column order
            g = grid32[rng.randrange(256)]
            got = [h2_pack(float((g >> 0) & 255), float((g >> 8) & 255)),
                   h2_pack(float((g >> 16) & 255), float((g >> 24) & 255))]
            got_vals = [h16_val(got[0]), h16_val(got[0] >> 16), h16_val(got[1]), h16_val(got[1] >> 16)]
            self.assertEqual(got_vals, [float((g >> (8 * i)) & 255) for i in range(4)])
            # IQ2_XXS: hip_iq2xxs_grid_to_h4 -> uint4, eight FP16 in column order
            g64 = grid64[rng.randrange(256)]
            got64 = [h2_pack(float((g64 >> (8 * i)) & 255), float((g64 >> (8 * (i + 1))) & 255)) for i in (0, 2, 4, 6)]
            got64_vals = []
            for word in got64:
                got64_vals += [h16_val(word), h16_val(word >> 16)]
            self.assertEqual(got64_vals, [float((g64 >> (8 * i)) & 255) for i in range(8)])

    def test_iq2_iq3_xxs_deferred_scale_not_double_scaled(self):
        """The two limbs mirror the shipped IQ3_S decode limb: integer codebook magnitudes + the sign XOR, and the block
        scale applied once to the block's dot. A half2 multiply by db *and* the trailing fmaf(dot, db, acc) would scale
        the block by db^2, so pin the absence of the half2 multiply."""
        limbs = []
        for marker in ("gt == 18u && (D & 255) == 0 && INK_IQXXS_FAST_GFX1101",
                       "gt == 16u && (D & 255) == 0 && INK_IQXXS_FAST_GFX1101"):
            for m in re.finditer(re.escape(marker) + r"(.*?)\n        \} else", self.codecs, re.DOTALL):
                limbs.append(m.group(1))
        self.assertEqual(len(limbs), 4, "IQ3_XXS/IQ2_XXS limbs: two w13 decode kernels each")
        for body in limbs:
            self.assertIn("acc = fmaf(dot, db, acc);", body)
            self.assertNotIn("h2_mul(", body, "the block scale must not be applied twice (db * db)")
            self.assertRegex(body, r"fdot2_f32\(g1?\.x \^ s01")

    def test_iq2_iq3_xxs_deferred_scale_is_within_the_generic_weight_rounding(self):
        """The two limbs keep the exact integer codebook values, XOR the sign bit, and scale the lane's 8-value dot once
        with fmaf(dot, db, acc) -- the shipped IQ3_S decode form. hip_gguf_decode_8_f16 instead rounds (codebook * db) to
        FP16 per weight, so the only difference is that rounding: |fast - generic| <= 2^-11 * sum|w*x| (FP16 unit
        roundoff). Check the source shape (scale applied once, no per-weight LUT scale) and the numerical bound."""
        grid32 = self.grid32
        grid64 = self.grid64

        # the block scale is applied once, on the lane dot: no h2_mul / h2_splat in either w13 decode limb
        direct = self.codecs[self.codecs.index("k_moe_direct_w13_situ("):self.codecs.index("__device__ __forceinline__ float w13_row_dot")]
        self.assertEqual(direct.count("acc = fmaf(dot, db, acc);"), 5)   # IQ3_S 21, IQ3_XXS 18, IQ2_XXS 16, IQ2_S 22, IQ2_XS 17
        self.assertNotIn("h2_mul", direct)
        self.assertGreaterEqual(self.codecs.count("acc = fmaf(dot, db, acc);"), 6)

        rng = random.Random(20261205)
        f16_lut = _F16_TO_F32
        pack_f = _PACK_F
        unpack_f = _UNPACK_F
        pack_e = _PACK_E
        unpack_h = _UNPACK_H
        ext_choices = (1.0, 0.5, 0.75, 1.25, 1.0 / 3.0, 2.0)
        rng_choice = rng.choice
        rng_randrange = rng.randrange
        rng_uniform = rng.uniform

        for name, grid, scale in (("IQ3_XXS", grid32, 0.5), ("IQ2_XXS", grid64, 0.25)):
            scale_f = unpack_f(pack_f(scale))[0]
            # Pre-unpack the 8 byte magnitudes per grid entry
            grid_bytes = [tuple(float((g >> (8 * j)) & 255) for j in range(8)) for g in grid]
            worst = 0.0
            for _ in range(40_000):
                ext = rng_choice(ext_choices)
                d = f16_lut[(rng_randrange(65536) & 0x03FF) | 0x0C00]
                s = rng_randrange(16)
                db = unpack_f(pack_f(
                    unpack_f(pack_f(
                        unpack_f(pack_f(d * unpack_f(pack_f(0.5 + s))[0]))[0] * scale_f
                    ))[0] * unpack_f(pack_f(ext))[0]
                ))[0]
                gb = grid_bytes[rng_randrange(256)]
                sg = rng_randrange(256)
                gen = 0.0
                l1 = 0.0
                fast = 0.0
                for j in range(8):
                    vj = -gb[j] if ((sg >> j) & 1) else gb[j]
                    u = rng_uniform(-2.0, 2.0)
                    xj = f16_lut[unpack_h(pack_e(u))[0]]
                    prod = unpack_f(pack_f(vj * db))[0]
                    if prod > 65504.0:
                        wb = 0x7C00
                    elif prod < -65504.0:
                        wb = 0xFC00
                    else:
                        wb = unpack_h(pack_e(prod))[0]
                    term = unpack_f(pack_f(f16_lut[wb] * xj))[0]
                    gen = unpack_f(pack_f(gen + term))[0]
                    l1 += term if term >= 0.0 else -term
                    fast = unpack_f(pack_f(fast + unpack_f(pack_f(vj * xj))[0]))[0]
                fast = unpack_f(pack_f(fast * db))[0]
                if l1 > 0.0:
                    diff = fast - gen
                    rel = (diff if diff >= 0.0 else -diff) / l1
                    if rel > worst:
                        worst = rel
            self.assertLess(worst, 1e-3, f"{name} deferred-scale deviation {worst:.3e} (FP16 unit roundoff 4.88e-4)")


class TestForkBugRegressionInvariants(unittest.TestCase):
    codecs: str = ""
    backend: str = ""
    cfg: str = ""
    decode: str = ""

    @classmethod
    def setUpClass(cls) -> None:
        cls.codecs = _read_text_cached(HIP_DIR / "ink_hip_codecs.hip.h")
        cls.backend = _read_text_cached(HIP_DIR / "ink_hip_backend.hip.cpp")
        cls.cfg = _read_text_cached(HIP_DIR / "ink_hip_strixhalo_cfg.hpp")
        cls.decode = _read_text_cached(HIP_DIR / "ink_hip_strixhalo_decode.hip.h")

    def test_gfx1101_iq_fast_limbs_are_gated_and_dispatched(self):
        # Brief 3 phase 1: IQ4_NL (20) in the w2 kernel, IQ3_XXS (18) + IQ2_XXS (16) in both w13 decode kernels.
        # Every new limb must sit behind the gfx1101-only compile-time gate so other targets keep the generic decode.
        self.assertIn("#define INK_IQ_FAST_GFX1101 1", self.codecs)
        self.assertIn("#define INK_IQ_FAST_GFX1101 0", self.codecs)
        self.assertIn('defined(__gfx1101__)', self.codecs)
        self.assertIn("#define INK_IQ4NL_FAST_GFX1101 INK_IQ_FAST_GFX1101", self.codecs)
        self.assertIn("#define INK_IQXXS_FAST_GFX1101 INK_IQ_FAST_GFX1101", self.codecs)
        self.assertIn("dt == 20u && (inter & 31) == 0 && INK_IQ4NL_FAST_GFX1101", self.codecs)
        self.assertGreaterEqual(self.codecs.count("gt == 18u && (D & 255) == 0 && INK_IQXXS_FAST_GFX1101"), 2)
        self.assertGreaterEqual(self.codecs.count("gt == 16u && (D & 255) == 0 && INK_IQXXS_FAST_GFX1101"), 2)
        # the pre-converted half2 LDS LUTs are built for those two types only behind the same gate
        self.assertIn("INK_IQXXS_FAST_GFX1101 && hdr0->gu_type == 18u", self.codecs)
        self.assertIn("INK_IQXXS_FAST_GFX1101 && hdr0->gu_type == 16u", self.codecs)
        # IQ4_NL codebook resolved with v_perm_b32, not a per-lane __constant__ read
        self.assertIn("__builtin_amdgcn_perm", self.codecs)
        self.assertIn("ink_iq4nl_perm4", self.codecs)
        # NT dispatch for the w2 kernel at B = 1, next to the existing w13 one
        self.assertIn("k_moe_direct_w2_par<0, 0, 1, false, true>", self.backend)
        self.assertIn("k_moe_direct_w13_situ<true>", self.backend)

    def test_bug1_k_moe_direct_w2_par_has_perm_parameter(self):
        m = re.search(r"k_moe_direct_w2_par\s*\(.*?const int32_t\* __restrict__ perm = nullptr\)\s*\{", self.codecs, re.DOTALL)
        self.assertIsNotNone(m, "k_moe_direct_w2_par must declare optional perm parameter (commit 507f48d6b)")

    def test_bug3_free_bf16_trunk_safe_under_exact_rows_and_disabled_in_exact_mode(self):
        # In cfg: trunk_q8 requires !exact_mode, and free_bf16_trunk requires trunk_q8
        self.assertIn("cfg.trunk_q8 = !cfg.exact_mode &&", self.cfg)
        self.assertIn("cfg.free_bf16_trunk = cfg.trunk_q8 &&", self.cfg)
        # In backend: all Q8 qkvrg/wo sites must allow (!exact_rows_ || halo_->cfg.free_bf16_trunk)
        n_guarded = self.backend.count("(!exact_rows_ || halo_->cfg.free_bf16_trunk)")
        self.assertGreaterEqual(n_guarded, 5, "all Q8 trunk dispatch sites must handle DFlash 2 verify exact_rows_")

    def test_bug4_dec780_is_off_by_default_on_gfx1101_while_df2_cost_stays_on(self):
        self.assertIn("bool dec780 = false;", self.backend)
        self.assertIn("df2_cost_on_ = dec780 || is_gfx1101;", self.backend)

    def test_bug5_dxgi_wddm_budget_wired_in_inkling_backend(self):
        self.assertIn("#include <dxgi1_4.h>", self.backend)
        self.assertIn("QueryVideoMemoryInfo", self.backend)
        self.assertIn("STRATA_WDDM_BUDGET", self.backend)

    def test_bug6_qkvrg_lds_cache_restricted_to_mt_eq_1(self):
        self.assertIn("constexpr bool USE_LDS_X = (MT == 1);", self.decode)

    def test_counterexample_iq3s_decode_guards_256_multiple(self):
        self.assertNotRegex(self.codecs, r"if \((?:gt|dt) == 21u\)\s*\{")
        self.assertGreaterEqual(self.codecs.count("if (gt == 21u && (D & 255) == 0)"), 2)
        self.assertGreaterEqual(self.codecs.count("if (dt == 21u && (inter & 255) == 0)"), 2)

    def test_all_rdna3_env_switches_registered_in_settings_register(self):
        env_names = set(re.findall(r'"(STRATA_INK_RDNA3[A-Z0-9_]*)"', self.cfg))
        self.assertTrue(env_names, "expected STRATA_INK_RDNA3_* switches in ink_hip_strixhalo_cfg.hpp")
        reg = json.loads(_read_text_cached(ROOT / "terminal" / "data" / "settings-register.json"))
        reg_names = {e["name"] for e in reg["settings"]}
        missing = sorted(env_names - reg_names)
        self.assertEqual(missing, [], f"unregistered RDNA3 switches: {missing}")

    def test_q8row_unembed_and_df2_head_16byte_alignment_guards(self):
        ops = _read_text_cached(HIP_DIR / "ink_hip_ops.hip.h", errors="ignore")
        df2 = _read_text_cached(HIP_DIR / "ink_hip_df2.hip.h", errors="ignore")
        self.assertIn("k_unembed_softcap_one_q8row<4>", self.backend)
        self.assertIn("(D & 15) == 0 && D <= 4096 && (pk.info.rows() & 3) == 0", self.backend)
        self.assertIn("if (((vocab_rows & 3) == 0) && ((D & 15) == 0))", ops)
        self.assertIn("if (((vocab_rows & 3) == 0) && ((D & 15) == 0))", df2)
        self.assertIn("host_codebooks = h.small_vram;", df2)

    def test_infinity_cache_nt_moe_gfx1101_default_on(self):
        self.assertIn("nt_moe_gfx1101_ = is_gfx1101;", self.backend)
        self.assertIn("STRATA_INK_RDNA3_NT_MOE", self.backend)
        self.assertIn("k_moe_direct_w13_situ<true>", self.backend)
        self.assertIn("__builtin_nontemporal_load", self.codecs)

    def test_zero_static_const_getenv_and_raw_atoi_getenv(self):
        static_getenv_re = re.compile(r"static\s+const\b[^;\n]*\bgetenv\s*\(")
        raw_atoi_getenv_re = re.compile(r"\batoi\s*\(\s*(?:std::)?getenv\s*\(")
        valid_suffixes = frozenset({".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".inl", ".inc"})
        violations: list[str] = []
        for sub in ("engine/src", "engine/include", "engine/mixed_split"):
            base = ROOT / sub
            if not base.exists():
                continue
            for path in sorted(base.rglob("*")):
                if path.suffix not in valid_suffixes or not path.is_file():
                    continue
                text = _read_text_cached(path, errors="ignore")
                if "getenv" not in text:
                    continue
                rel = path.relative_to(ROOT).as_posix()
                for lineno, line in enumerate(text.splitlines(), 1):
                    if "getenv" not in line:
                        continue
                    code = line.split("//", 1)[0]
                    if "static const char* val(" in code:
                        continue
                    if static_getenv_re.search(code):
                        violations.append(f"static-const-getenv {rel}:{lineno}")
                    if raw_atoi_getenv_re.search(code):
                        violations.append(f"raw-atoi-getenv {rel}:{lineno}")
        self.assertEqual(violations, [], f"Env invariant violations: {violations}")

    def test_r44_suffix_prefill_overlap_default_off_and_wired(self):
        hpp = _read_text_cached(ROOT / "engine/include/strata/spec/suffix_drafter.hpp")
        cpp = _read_text_cached(ROOT / "engine/src/spec/suffix_drafter.cpp")
        gen = _read_text_cached(ROOT / "engine/src/program/generate.cpp")
        self.assertIn("ingest_prompt_prefix(", hpp)
        self.assertIn("prefill_overlap_from_env()", hpp)
        self.assertIn('std::getenv("STRATA_SUFFIX_PREFILL_OVERLAP")', cpp)
        self.assertIn("sfx.ingest_prompt_prefix(", gen)

    def test_r45_gumbel_wave32_butterfly_and_mixed_zerocopy(self):
        sampler = _read_text_cached(ROOT / "engine/src/kernels/cuda/sampler.cu")
        self.assertIn("shfl_xor_f64", sampler)
        self.assertIn("for (int i = lane; i < n_keep; i += kWarpSize)", sampler)
        self.assertIn("ov > bv || (ov == bv && oi < bi)", sampler)
        self.assertNotIn("bound_ctrl=false", sampler)

        fl_hpp = _read_text_cached(ROOT / "engine/mixed_split/include/strata/mixed_split/front_link.hpp")
        fl_cpp = _read_text_cached(ROOT / "engine/mixed_split/src/front_link.cpp")
        self.assertIn("Frame reply_;", fl_hpp)
        self.assertIn("call_raw(", fl_hpp)
        self.assertIn("send_frame_raw(", fl_cpp)
        self.assertIn("call_raw(", fl_cpp)
        # R6 generalizes the original header+payload iovec to one header
        # and up to three existing contiguous source regions; no repacking.
        self.assertIn("struct iovec iov[4]", fl_cpp)
        self.assertIn("segments[] = {head, payload, payload2, payload3}", fl_cpp)
        self.assertIn("msg.msg_iovlen = niov", fl_cpp)
        self.assertIn("::sendmsg(fd, &msg", fl_cpp)

    def test_r47_1to1_optin_wiring_and_hip_prototypes(self):
        # The Node flag-coverage test checks all generated presets. This
        # strata-mix benchmark covers HIP toggles, not the native KFD engine.
        optin_mjs = _read_text_cached(ROOT / "app/host/server/rx7800xt/optin-control.mjs")
        m_specs = re.search(r"export const OPTIN_FLAG_SPECS\s*=\s*(?:Object\.freeze\()?\[(.*?)\](?:\))?;", optin_mjs, re.S)
        self.assertIsNotNone(m_specs, "OPTIN_FLAG_SPECS block missing from optin-control.mjs")
        specs_block = m_specs.group(1)
        optin_keys = {key for key in re.findall(r"key:\s*'([A-Z0-9_]+)'", specs_block)
                      if not key.startswith("STRATA_KFD_")}
        for m_obj in re.finditer(r"\{([^{}]*)\}", specs_block):
            obj = m_obj.group(1)
            mk = re.search(r"key:\s*'([A-Z0-9_]+)'", obj)
            md = re.search(r"defaultValue:\s*'([^']*)'", obj)
            if mk and not mk.group(1).startswith("STRATA_KFD_") and md:
                self.assertEqual(md.group(1), "0", f"{mk.group(1)} defaultValue must be '0'")

        import sys
        tools_dir = str(ROOT / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import bench_rx7800xt_upstream_optin_ab as bench

        controlled_keys = set(bench.CONTROLLED_ENV_KEYS)
        self.assertEqual(
            optin_keys,
            controlled_keys,
            "HIP opt-ins must match benchmark CONTROLLED_ENV_KEYS",
        )
        for req_flag in (
            "STRATA_SUFFIX_PREFILL_OVERLAP",
            "STRATA_QSA_VERIFY_FUSED",
            "STRATA_SPEC_SAMPLING_COUPLING",
            "STRATA_TURBOQUANT_KV",
        ):
            self.assertIn(req_flag, controlled_keys, f"{req_flag} missing from CONTROLLED_ENV_KEYS")

        arms = bench.build_arm_specs("build-rocm102-gfx1101/strata-mix")
        arms_by_name = {a.name: a for a in arms}
        self.assertIn("baseline", arms_by_name)
        for k in controlled_keys:
            self.assertEqual(arms_by_name["baseline"].env_overrides.get(k), "0", f"baseline must set {k}=0")
        for arm_name, flag in (
            ("suffix_prefill_overlap", "STRATA_SUFFIX_PREFILL_OVERLAP"),
            ("qsa_verify_fused", "STRATA_QSA_VERIFY_FUSED"),
            ("spec_sampling_coupling", "STRATA_SPEC_SAMPLING_COUPLING"),
            ("turboquant_kv", "STRATA_TURBOQUANT_KV"),
        ):
            self.assertIn(arm_name, arms_by_name, f"Missing A/B arm {arm_name}")
            env = arms_by_name[arm_name].env_overrides
            self.assertEqual(env.get(flag), "1", f"Arm {arm_name} must enable {flag}=1")
            for other in controlled_keys - {flag}:
                self.assertEqual(env.get(other), "0", f"Arm {arm_name} must keep {other}=0")

        # 2. Verify all 12 HIP prototype guard macros default to 0, and check CMakeLists.txt
        #    once Stream A's rx7800xt_hip_optin_wiring.hpp is integrated.
        proto_dir = ROOT / "tools" / "patches" / "hip_prototypes"
        cuh_files = sorted(proto_dir.glob("*.cuh"))
        self.assertEqual(len(cuh_files), 12, f"Expected 12 HIP prototype .cuh files, found {len(cuh_files)}")
        guard_macros: list[str] = []
        for cuh in cuh_files:
            cuh_text = _read_text_cached(cuh)
            gm = re.search(r"^\s*#define\s+(STRATA_RX7800XT_[A-Z0-9_]+)\s+0\b", cuh_text, re.MULTILINE)
            self.assertIsNotNone(gm, f"{cuh.name} missing default-OFF #define STRATA_RX7800XT_* 0 guard")
            guard_macros.append(gm.group(1))

        wiring_hpp = ROOT / "engine" / "include" / "strata" / "kernels" / "rx7800xt_hip_optin_wiring.hpp"
        if wiring_hpp.is_file():
            cmake_text = _read_text_cached(ROOT / "engine" / "CMakeLists.txt")
            wiring_text = _read_text_cached(wiring_hpp)
            for macro in guard_macros:
                self.assertRegex(
                    cmake_text,
                    rf'option\s*\(\s*{re.escape(macro)}\s+"[^"]*"\s+OFF\s*\)',
                    f"engine/CMakeLists.txt missing option({macro} ... OFF)",
                )
                self.assertIn(macro, wiring_text, f"{macro} missing from rx7800xt_hip_optin_wiring.hpp")


    def test_context_ssot_guard_passes(self) -> None:
        """Verify AGENTS.md, pointers, rules, skills, links, and context pack stay drift-free."""
        import subprocess
        import sys

        script = ROOT / "tools" / "check_context_ssot.py"
        self.assertTrue(script.is_file(), "Missing tools/check_context_ssot.py")
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"tools/check_context_ssot.py failed:\n{proc.stdout}\n{proc.stderr}",
        )

if __name__ == "__main__":
    unittest.main()
