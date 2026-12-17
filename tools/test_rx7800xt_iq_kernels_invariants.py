#!/usr/bin/env python3
"""Invariants and RDNA3 static audits for IQ kernels (R51 Stream 2).

Covers pengin0503/strata-RX7800XT R51 Stream 2:
  - engine/src/kernels/cuda/iq_kernels_vecdot.cuh
  - engine/src/kernels/cuda/iq_kernels_amd_lds.cuh
  - engine/src/kernels/cuda/iq_kernels_dequant.cuh

Verifies:
  1. Zero `__builtin_nontemporal_load` / `slc=1` MALL-bypass violations across all 3 headers,
     while preserving helper signatures and 4-byte-aligned cached 32-bit fast paths.
  2. `alignas(16)` / 16-byte alignment LDS hygiene on every `__shared__` array.
  3. Zero DPP `bound_ctrl=false` hazards.
  4. Env hygiene: zero `static const ... std::getenv` and zero raw `atoi(getenv(...))`.
  5. Redundant zero-shift (`<< 0` / `>> 0`) and duplicate load elimination invariants.
  6. `audit_shared_align.py` and `audit_rdna3_roofline.py --audit` pass with `P0=0 P1=0 P2=0`.
"""
from __future__ import annotations

import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CUDA_DIR = ROOT / "engine" / "src" / "kernels" / "cuda"
TOOLS_DIR = ROOT / "tools"

IQ_VEC = CUDA_DIR / "iq_kernels_vecdot.cuh"
IQ_LDS = CUDA_DIR / "iq_kernels_amd_lds.cuh"
IQ_DEQ = CUDA_DIR / "iq_kernels_dequant.cuh"

TARGET_FILES: tuple[Path, ...] = (IQ_VEC, IQ_LDS, IQ_DEQ)

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")


def _strip_comments(src: str) -> str:
    no_block = _RE_BLOCK_COMMENT.sub(
        lambda m: "\n" * m.group(0).count("\n"), src
    )
    return _RE_LINE_COMMENT.sub("", no_block)


class TestRx7800xtIqKernelsInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.sources: dict[Path, str] = {
            p: p.read_text(encoding="utf-8") for p in TARGET_FILES
        }
        self.code: dict[Path, str] = {
            p: _strip_comments(txt) for p, txt in self.sources.items()
        }

    def test_zero_nontemporal_load_and_slc_bypass(self) -> None:
        for path, raw in self.sources.items():
            self.assertNotIn(
                "__builtin_nontemporal_load",
                raw,
                f"{path.name} must not contain __builtin_nontemporal_load (RDNA3 P0 MALL bypass)",
            )
            self.assertIsNone(
                re.search(r"\bslc\s*=\s*1\b", raw),
                f"{path.name} must not reference slc=1 MALL bypass",
            )

        # Verify MALL-preserving helper signatures remain intact for downstream headers
        vec = self.code[IQ_VEC]
        for sym in (
            "get_int_b2_nt_t",
            "get_int_b2_nt",
            "get_int_b4_nt_t",
            "get_u16_nt_t",
            "get_u8_nt_t",
        ):
            self.assertIn(sym, vec, f"Missing compatibility helper {sym} in {IQ_VEC.name}")

        lds = self.code[IQ_LDS]
        for sym in ("iq_amd_nt_b2", "iq_amd_nt_u8"):
            self.assertIn(sym, lds, f"Missing compatibility helper {sym} in {IQ_LDS.name}")

        deq = self.code[IQ_DEQ]
        self.assertRegex(
            deq,
            r"#define\s+STRATA_NT_LOAD\s*\(\s*p\s*\)\s*\(\*\(p\)\)",
            f"STRATA_NT_LOAD must map to cached load (*(p)) in {IQ_DEQ.name}",
        )

    def test_lds_shared_alignment_16b_hygiene(self) -> None:
        # Every static (non-extern) __shared__ array must use alignas(16)
        re_static_shared = re.compile(
            r"^\s*__shared__\s+[^;]+\[[^\]]+\]\s*;", re.MULTILINE
        )
        re_extern_shared = re.compile(
            r"^\s*extern\s+__shared__\s+[^;]+\[\s*\]\s*;", re.MULTILINE
        )

        static_count = 0
        extern_count = 0
        for path, code in self.code.items():
            for m in re_static_shared.finditer(code):
                static_count += 1
                decl = m.group(0)
                self.assertIn(
                    "alignas(16)",
                    decl,
                    f"Static __shared__ declaration in {path.name} must use alignas(16): {decl.strip()}",
                )
            for m in re_extern_shared.finditer(code):
                extern_count += 1
                decl = m.group(0)
                self.assertRegex(
                    decl,
                    r"(?:__align__|alignas)\s*\(\s*16\s*\)",
                    f"Extern __shared__ declaration in {path.name} must be 16B aligned: {decl.strip()}",
                )

        self.assertGreaterEqual(static_count, 5, "Expected >= 5 static __shared__ arrays across IQ headers")
        self.assertGreaterEqual(extern_count, 3, "Expected >= 3 extern __shared__ arrays in iq_kernels_amd_lds.cuh")

    def test_zero_dpp_bound_ctrl_false(self) -> None:
        re_dpp_false = re.compile(
            r"__builtin_amdgcn_mov_dpp\s*\([^;]*,\s*(?:false|0)\s*\)",
            re.DOTALL,
        )
        for path, code in self.code.items():
            self.assertIsNone(
                re_dpp_false.search(code),
                f"{path.name} must not use __builtin_amdgcn_mov_dpp with bound_ctrl=false",
            )
            self.assertNotIn(
                "bound_ctrl=false",
                code,
                f"{path.name} must not contain bound_ctrl=false",
            )

    def test_env_hygiene_no_static_const_getenv_or_raw_atoi(self) -> None:
        re_static_const_getenv = re.compile(
            r"\bstatic\s+const\b[^;\n]*\b(?:std::)?getenv\s*\("
        )
        re_raw_atoi_getenv = re.compile(
            r"\b(?:std::)?atoi\s*\(\s*(?:std::)?getenv\s*\("
        )
        for path, code in self.code.items():
            self.assertIsNone(
                re_static_const_getenv.search(code),
                f"{path.name} must not cache std::getenv in static const",
            )
            self.assertIsNone(
                re_raw_atoi_getenv.search(code),
                f"{path.name} must not pass getenv directly to atoi",
            )

    def test_zero_redundant_zero_shifts_and_duplicate_loads(self) -> None:
        re_zero_shift = re.compile(r"(?:<<|>>)\s*0\b")
        for path, code in self.code.items():
            self.assertIsNone(
                re_zero_shift.search(code),
                f"{path.name} should not contain redundant << 0 or >> 0 shifts",
            )

        # Verify DotG<22> & DotG<17> load scales[iqs / 2] once into a local byte
        self.assertEqual(
            self.code[IQ_LDS].count("const uint8_t sc = bq2->scales[iqs / 2];"),
            2,
            "DotG<22> and DotG<17> should cache bq2->scales[iqs / 2] in a single load",
        )
        # Verify dq_iq1_m caches qh byte once and dq_q2_k hoists q0/q1 out of loop
        self.assertIn("const uint8_t qhb = x[ibs].qh[2 * ib + il / 2];", self.code[IQ_DEQ])
        self.assertIn("const uint8_t q0 = q[il + 0], q1 = q[il + 16];", self.code[IQ_DEQ])

    def test_audit_shared_align_zero_findings(self) -> None:
        cmd = [
            sys.executable,
            str(TOOLS_DIR / "audit_shared_align.py"),
            "--fail-on",
            "P2",
            *(str(p) for p in TARGET_FILES),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(
            res.returncode,
            0,
            f"audit_shared_align.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        )
        self.assertIn("P0=0 P1=0 P2=0", res.stdout)

    def test_audit_rdna3_roofline_zero_findings(self) -> None:
        cmd = [
            sys.executable,
            str(TOOLS_DIR / "audit_rdna3_roofline.py"),
            "--audit",
            *(str(p) for p in TARGET_FILES),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(
            res.returncode,
            0,
            f"audit_rdna3_roofline.py --audit failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        )
        self.assertIn("P0=0 P1=0 P2=0", res.stdout)


if __name__ == "__main__":
    unittest.main()
