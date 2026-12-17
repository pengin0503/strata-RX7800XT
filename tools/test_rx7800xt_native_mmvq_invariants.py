#!/usr/bin/env python3
"""Invariants and RDNA3 static-audit verification for RX 7800 XT native MMVQ / BF16 kernels.

Verifies:
  - engine/src/kernels/cuda/native_mmvq_quant_single.cuh
  - engine/src/kernels/cuda/native_mmvq_packed.cuh
  - engine/src/kernels/cuda/native_bf16.cu

Checks:
  1. Zero __builtin_nontemporal_load / nontemporal_load (MALL-preserving cached loads on gfx1101).
  2. Every __shared__ array declaration uses alignas(16) (ROCm/TheRock#10272 LDS hygiene).
  3. 5-step Wave32 reductions and zero DPP bound_ctrl=false.
  4. Env hygiene: zero static const ... getenv(), zero raw std::atoi / atoi(getenv()).
  5. Zero-work launch guards and hoisted loop-invariant scale/row pointers.
  6. Both tools/audit_shared_align.py and tools/audit_rdna3_roofline.py --audit report
     P0=0 P1=0 P2=0 across all 3 files.
"""
from __future__ import annotations

import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
CUDA_DIR = ROOT / "engine" / "src" / "kernels" / "cuda"

TARGET_FILES: tuple[Path, ...] = (
    CUDA_DIR / "native_mmvq_quant_single.cuh",
    CUDA_DIR / "native_mmvq_packed.cuh",
    CUDA_DIR / "native_bf16.cu",
)

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")


def _strip_comments(text: str) -> str:
    return _RE_LINE_COMMENT.sub("", _RE_BLOCK_COMMENT.sub("", text))


class TestRx7800XtNativeMmvqInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.sources: dict[str, str] = {}
        self.codes: dict[str, str] = {}
        for path in TARGET_FILES:
            self.assertTrue(path.is_file(), f"Missing target file: {path}")
            src = path.read_text(encoding="utf-8")
            self.sources[path.name] = src
            self.codes[path.name] = _strip_comments(src)

    def test_zero_nontemporal_loads(self) -> None:
        for name, src in self.sources.items():
            self.assertNotIn(
                "__builtin_nontemporal_load",
                src,
                f"{name} must not use __builtin_nontemporal_load (RDNA3 MALL regression)",
            )
            self.assertNotIn(
                "nontemporal_load",
                src,
                f"{name} must not reference nontemporal_load",
            )

        # Verify MALL-preserving cached load paths remain intact.
        self.assertIn("#define STRATA_Q8P_LOAD(p) (*(p))", self.codes["native_mmvq_packed.cuh"])
        self.assertRegex(
            self.codes["native_bf16.cu"],
            r"uint32_t\s+bf16_ld_w32\s*\(\s*const\s+uint32_t\*\s+p\s*\)\s*\{\s*return\s+__ldg\s*\(\s*p\s*\)\s*;\s*\}",
        )

    def test_shared_arrays_use_alignas_16(self) -> None:
        shared_decl_re = re.compile(r"__shared__\s+[^;\n]*\[[^;\n]*;")
        for name, code in self.codes.items():
            decls = shared_decl_re.findall(code)
            self.assertGreater(len(decls), 0, f"Expected __shared__ array declarations in {name}")
            for decl in decls:
                self.assertIn(
                    "alignas(16)",
                    decl,
                    f"{name}: __shared__ array missing alignas(16): {decl}",
                )

    def test_wave32_five_step_reductions_and_zero_dpp_bound_ctrl_false(self) -> None:
        dpp_false_re = re.compile(r"__builtin_amdgcn_update_dpp\s*\([^;]*,\s*false\s*\)")
        for name, code in self.codes.items():
            self.assertIsNone(
                dpp_false_re.search(code),
                f"{name}: DPP update_dpp with bound_ctrl=false is forbidden",
            )

        # native_mmvq_quant_single.cuh uses canonical 5-step Wave32 primitives.
        qsingle = self.codes["native_mmvq_quant_single.cuh"]
        self.assertIn("strata::core::wave32_reduce_sum_f32(x)", qsingle)
        self.assertIn("strata::core::wave32_reduce_max_f32(x)", qsingle)

        # native_bf16.cu mmvf_warp_sum has all 5 Wave32 butterfly steps (16, 8, 4, 2, 1) with bound_ctrl=true.
        bf16 = self.codes["native_bf16.cu"]
        for token in (
            "__builtin_amdgcn_permlanex16",
            "0x168, 0xf, 0xf, true",
            "0x164, 0xf, 0xf, true",
            "0x162, 0xf, 0xf, true",
            "0x161, 0xf, 0xf, true",
            "for (int offset = 16; offset > 0; offset >>= 1)",
        ):
            self.assertIn(token, bf16, f"native_bf16.cu missing Wave32 5-step token: {token}")

    def test_env_hygiene(self) -> None:
        static_const_getenv_re = re.compile(r"static\s+const\b[^;\n]*\bgetenv\s*\(")
        raw_atoi_re = re.compile(r"\b(?:std::)?atoi\s*\(")
        for name, code in self.codes.items():
            self.assertIsNone(
                static_const_getenv_re.search(code),
                f"{name}: static const ... getenv() is forbidden",
            )
            self.assertIsNone(
                raw_atoi_re.search(code),
                f"{name}: raw atoi() is forbidden; use strtol-based parser",
            )

    def test_zero_work_launch_guards_and_hoisted_loop_invariants(self) -> None:
        packed = self.codes["native_mmvq_packed.cuh"]
        self.assertIn("if (w.n_in <= 0 || w.n_out <= 0) return;", packed)
        self.assertIn("if (grid <= 0) return;", packed)
        self.assertIn("const half* row_dpl = dpl + row_base;", packed)
        self.assertIn("const int8_t* row_sc = sc + row_base * 16 + scale_offset;", packed)
        self.assertIn("const int8_t* row_sc = sc + r + scale_offset;", packed)
        self.assertIn("const half* row_dpl = dpl + r / sizeof(half);", packed)

        bf16 = self.codes["native_bf16.cu"]
        self.assertIn("if (n_in <= 0 || n_out <= 0 || n_tok <= 0) return;", bf16)
        self.assertIn("if (ncols <= 0 || n_in <= 0 || n_out <= 0) return;", bf16)
        self.assertIn("const uint32_t* w_rows[RPB];", bf16)
        self.assertIn("const float2* xk_base[NT];", bf16)

        qsingle = self.codes["native_mmvq_quant_single.cuh"]
        self.assertIn("const Q81Block* x_sub = x + (iqs / 4);", qsingle)
        self.assertIn("const int* q8_ptr = reinterpret_cast<const int*>(x_sub->qs);", qsingle)

    def test_audit_shared_align_clean(self) -> None:
        script = TOOLS_DIR / "audit_shared_align.py"
        self.assertTrue(script.is_file(), f"Missing audit script: {script}")
        proc = subprocess.run(
            [sys.executable, str(script), *(str(p) for p in TARGET_FILES)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"audit_shared_align.py failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("P0=0 P1=0 P2=0", proc.stdout, f"Unexpected audit_shared_align output:\n{proc.stdout}")

    def test_audit_rdna3_roofline_clean(self) -> None:
        script = TOOLS_DIR / "audit_rdna3_roofline.py"
        self.assertTrue(script.is_file(), f"Missing audit script: {script}")
        proc = subprocess.run(
            [sys.executable, str(script), "--audit", *(str(p) for p in TARGET_FILES)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"audit_rdna3_roofline.py failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("P0=0 P1=0 P2=0", proc.stdout, f"Unexpected audit_rdna3_roofline output:\n{proc.stdout}")


if __name__ == "__main__":
    unittest.main()
