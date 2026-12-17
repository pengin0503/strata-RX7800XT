#!/usr/bin/env python3
"""Invariants and RDNA3 static audits for rdna_gr, mix_mad1_gfx1101, and vhead_bitplane.

Covers pengin0503/strata-RX7800XT R51 Stream 6:
  - engine/src/kernels/cuda/rdna_gr.cu
  - engine/src/kernels/cuda/mix_mad1_gfx1101.cu
  - engine/src/kernels/cuda/vhead_bitplane.cu

Verifies:
  1. Zero `__builtin_nontemporal_load` / `nontemporal_load` across all 3 files (MALL-preserving `__ldg`).
  2. `alignas(16)` LDS hygiene on all `__shared__` array declarations.
  3. Wave32 (`__AMDGCN_WAVEFRONT_SIZE == 32`) 5-step reductions & zero DPP `bound_ctrl=false`.
  4. Dynamic env hygiene (zero `static const ... std::getenv`, zero raw `atoi(getenv(...))` / `std::atoi`).
  5. Bit-exact address/scale hoisting optimizations in hot loops.
  6. `audit_shared_align.py` and `audit_rdna3_roofline.py --audit` on all 3 files (`P0=0 P1=0 P2=0`).
"""
from __future__ import annotations

import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CUDA_DIR = ROOT / "engine" / "src" / "kernels" / "cuda"
RDNA_GR_CU = CUDA_DIR / "rdna_gr.cu"
MIX_MAD1_CU = CUDA_DIR / "mix_mad1_gfx1101.cu"
VHEAD_CU = CUDA_DIR / "vhead_bitplane.cu"
TARGET_FILES = (RDNA_GR_CU, MIX_MAD1_CU, VHEAD_CU)


def _strip_comments(src: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", no_block)


class TestRdnaGrMad1VheadInvariants(unittest.TestCase):
    def setUp(self):
        self.texts = {p: p.read_text(encoding="utf-8") for p in TARGET_FILES}
        self.codes = {p: _strip_comments(txt) for p, txt in self.texts.items()}

    def test_zero_nontemporal_load_and_mall_preserving_ldg(self):
        for p, text in self.texts.items():
            self.assertNotIn(
                "nontemporal_load",
                text,
                f"{p.name}: must not contain __builtin_nontemporal_load / nontemporal_load",
            )

        # Verify MALL-preserving cached __ldg loads in each file
        rdna_code = self.codes[RDNA_GR_CU]
        self.assertRegex(
            rdna_code,
            r"uint4\s+ntload\s*\(\s*const\s+uint4\*\s*p\s*\)\s*\{\s*return\s+__ldg\s*\(\s*p\s*\)\s*;\s*\}",
        )
        self.assertRegex(
            rdna_code,
            r"uint2\s+ntload2\s*\(\s*const\s+uint2\*\s*p\s*\)\s*\{\s*return\s+__ldg\s*\(\s*p\s*\)\s*;\s*\}",
        )

        mix_code = self.codes[MIX_MAD1_CU]
        self.assertIn("__ldg(row_c4 + blk * 32)", mix_code)
        self.assertIn("bf16x8_dot_f32(__ldg(&row_w8[i])", mix_code)

        vhead_code = self.codes[VHEAD_CU]
        self.assertRegex(
            vhead_code,
            r"T\s+vhead_load_scalar_nt\s*\(\s*const\s+T\*\s*ptr\s*\)\s*\{[^}]*#if\s+defined\(__HIP_DEVICE_COMPILE__\)\s*return\s+__ldg\s*\(\s*ptr\s*\)\s*;",
        )

    def test_shared_arrays_use_alignas_16(self):
        shared_array_re = re.compile(r"__shared__\s+[^;]*\[[^\]]+\][^;]*;", re.MULTILINE)
        for p, code in self.codes.items():
            matches = shared_array_re.findall(code)
            self.assertGreater(len(matches), 0, f"{p.name}: expected at least one __shared__ array")
            for decl in matches:
                self.assertIn(
                    "alignas(16)",
                    decl,
                    f"{p.name}: __shared__ array missing alignas(16): {decl}",
                )
            self.assertNotIn(
                "__shared__ __align__(16)",
                code,
                f"{p.name}: use standard alignas(16) instead of __align__(16)",
            )

    def test_wave32_assertions_5step_reductions_and_zero_dpp_bound_ctrl_false(self):
        dpp_false_re = re.compile(r"__builtin_amdgcn_update_dpp\s*\([^)]*,\s*false\s*\)")
        for p, code in self.codes.items():
            self.assertIn(
                "static_assert(__AMDGCN_WAVEFRONT_SIZE == 32",
                code,
                f"{p.name}: missing Wave32 static_assert",
            )
            self.assertNotRegex(
                code,
                dpp_false_re,
                f"{p.name}: found __builtin_amdgcn_update_dpp with bound_ctrl=false",
            )

        # 5-step Wave32 reduction checks
        rdna_code = self.codes[RDNA_GR_CU]
        self.assertIn("if constexpr (Step == 5) return x;", rdna_code)
        self.assertIn("STRATA_GR_DPP(v, 0xB1)", rdna_code)
        self.assertIn("STRATA_GR_DPP(v, 0x140)", rdna_code)
        self.assertIn("__builtin_amdgcn_permlanex16(", rdna_code)

        mix_code = self.codes[MIX_MAD1_CU]
        for off in (1, 2, 4, 8, 16):
            self.assertIn(f"wave32_dpp_xor_f32<{off}>(v)", mix_code)
        self.assertIn("for (int off = 16; off > 0; off >>= 1)", mix_code)

        vhead_code = self.codes[VHEAD_CU]
        self.assertIn("strata::core::wave32_reduce_sum_f32(", vhead_code)
        self.assertIn("strata::core::wave32_reduce_sum_f64(", vhead_code)

    def test_env_hygiene_no_static_const_getenv_or_raw_atoi(self):
        static_env_re = re.compile(
            r"\bstatic\s+(?:const\s+)?(?:bool|int|auto|const\s+char\*)\b[^\n;]*getenv\s*\("
        )
        raw_atoi_getenv_re = re.compile(r"\b(?:std::)?atoi\s*\(\s*(?:std::)?getenv\s*\(")
        any_atoi_re = re.compile(r"\b(?:std::)?atoi\s*\(")
        for p, code in self.codes.items():
            self.assertNotRegex(
                code,
                static_env_re,
                f"{p.name}: must not cache getenv() in static / static const",
            )
            self.assertNotRegex(
                code,
                raw_atoi_getenv_re,
                f"{p.name}: must never use raw atoi(getenv(...))",
            )
            self.assertNotRegex(
                code,
                any_atoi_re,
                f"{p.name}: use std::strtol instead of atoi for env parsing",
            )

    def test_bit_exact_address_hoisting_invariants(self):
        self.assertIn("const uint8_t* chunk_codes = codes + static_cast<size_t>(chunk_base) * row_bytes;", self.codes[MIX_MAD1_CU])
        self.assertIn("const uint16_t* chunk_bf16_scale =", self.codes[MIX_MAD1_CU])
        self.assertIn("const uint2* hi2_k = hi2_base + (size_t) k_blk0 * 32u;", self.codes[VHEAD_CU])
        self.assertIn("const uint32_t* hi1_k = hi1_base + (size_t) (k_blk0 * 2) * 32u;", self.codes[VHEAD_CU])
        self.assertIn("const int e0 = c * N + h * H;", self.codes[RDNA_GR_CU])


class TestRdnaGrMad1VheadStaticAudits(unittest.TestCase):
    def test_audit_shared_align_zero_findings(self):
        res = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "audit_shared_align.py"), *(str(p) for p in TARGET_FILES)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"audit_shared_align failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("Scanned 3 files | P0=0 P1=0 P2=0", res.stdout)

    def test_audit_rdna3_roofline_zero_findings(self):
        res = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "audit_rdna3_roofline.py"), "--audit", *(str(p) for p in TARGET_FILES)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"audit_rdna3_roofline failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("Files: 3 | P0=0 P1=0 P2=0", res.stdout)


if __name__ == "__main__":
    unittest.main()
