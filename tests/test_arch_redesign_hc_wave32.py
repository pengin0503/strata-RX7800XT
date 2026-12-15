#!/usr/bin/env python3
"""Hardware-free regression tests for Lane 1 (HC Wave32 Architecture Overhaul).

Verifies:
  (a) Unified gfx1101 Wave32 fused HC + direct block_q8_1 producer path exists
      and defaults ON for gfx1101 with STRATA_GFX11_HC_SUPERFUSE env override,
      plus HcWave32LayoutDesc / hc_wave32_pack_bf16 / selective Q8_0 contract.
  (b) Zero `static const ... std::getenv` and zero `std::atoi` / `atoi(getenv)`
      hazards across all owned HC files.
  (c) Balanced `#if` / `#ifdef` / `#ifndef` / `#endif` across all owned files.
  (d) Zero DPP `bound_ctrl=false` hazards (`__builtin_amdgcn_update_dpp`,
      `__builtin_amdgcn_mov_dpp`, `__hip_ds_swizzle`).
  (e) `tools/audit_shared_align.py` reports P0=0 P1=0 P2=0 on all modified
      CUDA/HIP kernel files.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]

OWNED_KERNEL_FILES: tuple[Path, ...] = (
    ROOT / "engine/src/kernels/cuda/fused_gr.cu",
    ROOT / "engine/src/kernels/cuda/fused_gr_split_amd.cuh",
    ROOT / "engine/src/kernels/cuda/fused_gr_q8_part1.cuh",
    ROOT / "engine/src/kernels/cuda/fused_gr_q8_part2.cuh",
    ROOT / "engine/src/kernels/cuda/rdna_gr.cu",
)

OWNED_HEADER_FILE: Path = ROOT / "engine/include/strata/kernels/fused_gr.hpp"
ALL_OWNED_FILES: tuple[Path, ...] = OWNED_KERNEL_FILES + (OWNED_HEADER_FILE,)

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")


def _strip_comments(text: str) -> str:
    return _RE_LINE_COMMENT.sub("", _RE_BLOCK_COMMENT.sub("", text))


class TestArchRedesignHcWave32(unittest.TestCase):
    def test_a_fused_hc_superfuse_and_wave32_layout_contract(self) -> None:
        hpp = OWNED_HEADER_FILE.read_text(encoding="utf-8")
        rdna = (ROOT / "engine/src/kernels/cuda/rdna_gr.cu").read_text(encoding="utf-8")
        split_amd = (ROOT / "engine/src/kernels/cuda/fused_gr_split_amd.cuh").read_text(encoding="utf-8")
        q8_p1 = (ROOT / "engine/src/kernels/cuda/fused_gr_q8_part1.cuh").read_text(encoding="utf-8")
        q8_p2 = (ROOT / "engine/src/kernels/cuda/fused_gr_q8_part2.cuh").read_text(encoding="utf-8")
        fgr = (ROOT / "engine/src/kernels/cuda/fused_gr.cu").read_text(encoding="utf-8")

        # Descriptor & packing contract in fused_gr.hpp
        for sym in (
            "enum class HcWeightLayoutKind",
            "enum class HcMallResidencyHint",
            "struct HcWave32LayoutDesc",
            "hc_wave32_pack_bf16",
            "hc_make_wave32_layout_desc",
            "hc_gfx11_superfuse_enabled",
            "selective_q8_parity_gated",
            "skip_fp32_mixed_write",
            "wave32_layout",
        ):
            self.assertIn(sym, hpp, f"missing {sym} in fused_gr.hpp")

        # Unified gfx1101 superfuse flag defaults ON on gfx1101 with lock-free atomic + strtol
        for name, src in (("rdna_gr.cu", rdna), ("fused_gr_split_amd.cuh", split_amd)):
            self.assertIn("STRATA_GFX11_HC_SUPERFUSE", src, f"missing env flag in {name}")
            self.assertIn('gfx_arch_is(p.gcnArchName, "gfx1101")', src, f"missing gfx1101 default-ON check in {name}")
            self.assertIn("std::atomic<int>", src, f"missing lock-free std::atomic in {name}")

        self.assertIn("std::strtol", rdna)
        self.assertIn("rdna_gr_down_superfuse", rdna)
        self.assertIn("rdna_gr_up_superfuse_q81", rdna)
        self.assertIn("rdna_gr_superfuse_active", rdna)
        self.assertIn("STRATA_GR_LAUNCH_BOUNDS", rdna)

        # Direct block_q8_1 emission kernels wired in split_amd, q8_part1/2, and fused_gr.cu
        self.assertIn("gr_up_gfx11_wave32_q81_kernel", split_amd)
        self.assertIn("gr_up_q8_gfx11_superfuse_kernel", q8_p1)
        self.assertIn("gr_up_q8_gfx11_superfuse_kernel", q8_p2)
        self.assertIn("hc_wave32_pack_bf16_kernel", fgr)
        self.assertIn("hc_gfx11_superfuse_enabled", fgr)
        self.assertIn("rdna_gr_superfuse_active", fgr)

    def test_b_no_static_const_getenv_and_no_atoi_getenv(self) -> None:
        re_static_const_getenv = re.compile(r"\bstatic\s+const\b[^\n;]*\b(?:std::)?getenv\s*\(")
        re_atoi = re.compile(r"\b(?:std::)?atoi\s*\(")
        for path in ALL_OWNED_FILES:
            code = _strip_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(
                re_static_const_getenv.search(code),
                f"Forbidden static const std::getenv in {path.name}",
            )
            self.assertIsNone(
                re_atoi.search(code),
                f"Forbidden atoi() in {path.name}; use std::strtol instead",
            )

    def test_c_balanced_preprocessor_conditionals(self) -> None:
        re_open = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef)\b")
        re_close = re.compile(r"^\s*#\s*endif\b")
        for path in ALL_OWNED_FILES:
            depth = 0
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if re_open.match(line):
                    depth += 1
                elif re_close.match(line):
                    depth -= 1
                    self.assertGreaterEqual(depth, 0, f"Unmatched #endif at {path.name}:{lineno}")
            self.assertEqual(depth, 0, f"Unclosed #if/#ifdef/#ifndef in {path.name} (depth={depth})")

    def test_d_no_dpp_bound_ctrl_false_hazards(self) -> None:
        re_update_dpp_false = re.compile(r"__builtin_amdgcn_update_dpp\s*\([^;]*,\s*false\s*\)")
        re_mov_dpp_false = re.compile(r"__builtin_amdgcn_mov_dpp\s*\([^;]*,\s*false\s*\)")
        re_swizzle_false = re.compile(r"__hip_ds_swizzle\s*\([^;]*false\s*\)")
        for path in ALL_OWNED_FILES:
            code = _strip_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(re_update_dpp_false.search(code), f"DPP update_dpp bound_ctrl=false hazard in {path.name}")
            self.assertIsNone(re_mov_dpp_false.search(code), f"DPP mov_dpp bound_ctrl=false hazard in {path.name}")
            self.assertIsNone(re_swizzle_false.search(code), f"ds_swizzle bound_ctrl=false hazard in {path.name}")

    def test_e_audit_shared_align_zero_findings(self) -> None:
        cmd = [
            sys.executable,
            str(ROOT / "tools/audit_shared_align.py"),
            "--json",
            "--fail-on",
            "P2",
            *(str(p) for p in OWNED_KERNEL_FILES),
        ]
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"audit_shared_align failed:\n{res.stdout}\n{res.stderr}")
        report = json.loads(res.stdout)
        self.assertEqual(report["counts"], {"P0": 0, "P1": 0, "P2": 0}, f"Unexpected alignment findings: {report}")


if __name__ == "__main__":
    unittest.main()
