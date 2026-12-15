#!/usr/bin/env python3
"""Hardware-free regression tests for Wave 2 Lane 4:
Activation Quantization, Norm, RoPE & Elementwise 1-Read/1-Write Roofline Fusion.

Verifies:
  1. Lock-free atomic STRATA_GFX11_ACT_SUPERFUSE toggle (default ON on gfx1101,
     std::atomic + std::strtol, guarded for Linux CUDA compatibility) across all 5 files.
  2. Vectorized float4/uint4 and fused 1-read/1-write paths (rms_norm -> block_q8_1,
     rope + scale, silu * gate -> block_q8_1, multi-image quantize, bulk half16/mapped-copy).
  3. Explicit Wave32 __launch_bounds__ and Wave32 static_asserts.
  4. tools/audit_shared_align.py reports P0=0 P1=0 P2=0 across all 5 kernel files.
  5. Zero DPP bound_ctrl=false hazards (__builtin_amdgcn_update_dpp, __builtin_amdgcn_mov_dpp,
     __hip_ds_swizzle).
  6. Zero banned env patterns (static const ... std::getenv, std::atoi / atoi).
  7. Balanced #if / #ifdef / #ifndef / #endif directives across all 5 kernel files.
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
    ROOT / "engine/src/kernels/cuda/quantize_act.cu",
    ROOT / "engine/src/kernels/cuda/native_gr_norm.cu",
    ROOT / "engine/src/kernels/cuda/native_gr_postops.cu",
    ROOT / "engine/src/kernels/cuda/native_rope.cu",
    ROOT / "engine/src/kernels/cuda/elementwise.cu",
)

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")


def _strip_comments(text: str) -> str:
    return _RE_LINE_COMMENT.sub("", _RE_BLOCK_COMMENT.sub("", text))


class TestWave2ActNormRopeFusion(unittest.TestCase):
    def test_1_lockfree_atomic_superfuse_toggle_and_cuda_compat(self) -> None:
        for path in OWNED_KERNEL_FILES:
            src = path.read_text(encoding="utf-8")
            code = _strip_comments(src)
            self.assertIn("STRATA_GFX11_ACT_SUPERFUSE", code, f"missing STRATA_GFX11_ACT_SUPERFUSE in {path.name}")
            self.assertIn("std::atomic<int>", code, f"missing lock-free std::atomic<int> in {path.name}")
            self.assertIn("std::strtol", code, f"missing std::strtol parser in {path.name}")
            self.assertIn(
                'gfx_arch_is(p.gcnArchName, "gfx1101")',
                code,
                f"missing gfx1101 default-ON detection in {path.name}",
            )
            self.assertIn("__HIP_PLATFORM_AMD__", code, f"missing HIP/CUDA guard in {path.name}")
            self.assertIn("__launch_bounds__", code, f"missing explicit __launch_bounds__ in {path.name}")
            self.assertIn("__AMDGCN_WAVEFRONT_SIZE == 32", code, f"missing Wave32 guard/assert in {path.name}")

    def test_2_vectorized_and_fused_roofline_paths_present(self) -> None:
        qa = (ROOT / "engine/src/kernels/cuda/quantize_act.cu").read_text(encoding="utf-8")
        norm = (ROOT / "engine/src/kernels/cuda/native_gr_norm.cu").read_text(encoding="utf-8")
        post = (ROOT / "engine/src/kernels/cuda/native_gr_postops.cu").read_text(encoding="utf-8")
        rope = (ROOT / "engine/src/kernels/cuda/native_rope.cu").read_text(encoding="utf-8")
        ew = (ROOT / "engine/src/kernels/cuda/elementwise.cu").read_text(encoding="utf-8")

        for sym in (
            "swilu_quantize_q8_0_vec4_kernel",
            "swilu_quantize_q8_1_vec4_kernel",
            "swilu_quantize_q8_1_superfuse",
            "swilu_quantize_q8_K_vec4_kernel",
            "quantize_images_vec4_kernel",
            "float4",
            "uint4",
            "q8_1_ds",
            "q8_1_quant",
        ):
            self.assertIn(sym, qa, f"missing {sym} in quantize_act.cu")

        for sym in (
            "weighted_rms_norm_vec4",
            "weighted_rms_norm_q8_1_superfuse_kernel",
            "native_gr_rms_norm_q8_1_superfuse",
            "float4",
            "q8_1_ds",
            "q8_1_quant",
        ):
            self.assertIn(sym, norm, f"missing {sym} in native_gr_norm.cu")

        for sym in (
            "down_silu_f4_q8_1_superfuse_kernel",
            "pre_gated_f4_q8_1_superfuse_kernel",
            "native_gr_down_silu_q8_1_superfuse",
            "native_gr_pre_gated_q8_1_superfuse",
            "float4",
            "q8_1_ds",
        ):
            self.assertIn(sym, post, f"missing {sym} in native_gr_postops.cu")

        for sym in (
            "apply_vec4",
            "apply_rope_scale_vec4",
            "native_rope_apply_scale",
            "float4",
        ):
            self.assertIn(sym, rope, f"missing {sym} in native_rope.cu")

        for sym in (
            "to_half16_f4x2_kernel",
            "copy_i32_from_mapped_u4_kernel",
            "silu_mul_q8_1_superfuse_kernel",
            "silu_mul_q8_1_superfuse",
            "rms_norm_weighted_q8_1_superfuse_kernel",
            "rms_norm_weighted_q8_1_superfuse",
            "float4",
            "uint4",
        ):
            self.assertIn(sym, ew, f"missing {sym} in elementwise.cu")

    def test_3_audit_shared_align_zero_findings(self) -> None:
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

    def test_4_zero_dpp_bound_ctrl_false_hazards(self) -> None:
        re_update_dpp_false = re.compile(r"__builtin_amdgcn_update_dpp\s*\([^;]*,\s*false\s*\)")
        re_mov_dpp_false = re.compile(r"__builtin_amdgcn_mov_dpp\s*\([^;]*,\s*false\s*\)")
        re_swizzle_false = re.compile(r"__hip_ds_swizzle\s*\([^;]*false\s*\)")
        for path in OWNED_KERNEL_FILES:
            code = _strip_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(re_update_dpp_false.search(code), f"DPP update_dpp bound_ctrl=false hazard in {path.name}")
            self.assertIsNone(re_mov_dpp_false.search(code), f"DPP mov_dpp bound_ctrl=false hazard in {path.name}")
            self.assertIsNone(re_swizzle_false.search(code), f"ds_swizzle bound_ctrl=false hazard in {path.name}")

    def test_5_zero_banned_env_patterns(self) -> None:
        re_static_const_getenv = re.compile(r"\bstatic\s+const\b[^\n;]*\b(?:std::)?getenv\s*\(")
        re_atoi = re.compile(r"\b(?:std::)?atoi\s*\(")
        for path in OWNED_KERNEL_FILES:
            code = _strip_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(
                re_static_const_getenv.search(code),
                f"Forbidden static const std::getenv in {path.name}",
            )
            self.assertIsNone(
                re_atoi.search(code),
                f"Forbidden atoi() in {path.name}; use std::strtol instead",
            )

    def test_6_balanced_preprocessor_conditionals(self) -> None:
        re_open = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef)\b")
        re_close = re.compile(r"^\s*#\s*endif\b")
        for path in OWNED_KERNEL_FILES:
            depth = 0
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if re_open.match(line):
                    depth += 1
                elif re_close.match(line):
                    depth -= 1
                    self.assertGreaterEqual(depth, 0, f"Unmatched #endif at {path.name}:{lineno}")
            self.assertEqual(depth, 0, f"Unclosed #if/#ifdef/#ifndef in {path.name} (depth={depth})")


if __name__ == "__main__":
    unittest.main()
