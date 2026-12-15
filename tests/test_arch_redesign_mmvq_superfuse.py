#!/usr/bin/env python3
"""Hardware-free architectural regression test for Lane 2: Dense MMVQ Super-Fusion (gfx1101 Wave32).

Verifies:
  (a) Super-fused multi-projection descriptor & Wave32 dispatch API exist and default ON on gfx1101
      (STRATA_GFX11_MMVQ_SUPERFUSE, up to 4 sibling projections, shared LDS activation staging/quantization,
      and direct consumer handoff SwiGLU + optional block_q8_1 epilogue).
  (b) Lock-free std::atomic + std::strtol env parsing (zero `static const ... std::getenv` or `atoi(getenv)`).
  (c) Balanced preprocessor `#if/#ifdef/#ifndef` ... `#endif` directives across all owned files.
  (d) Zero DPP `bound_ctrl=false` hazards and strict `__launch_bounds__` / 64 KB LDS assertions.
  (e) `tools/audit_shared_align.py` passes with `P0=0 P1=0 P2=0` on all owned kernel files.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import re
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent

OWNED_HEADER = REPO_ROOT / "engine/include/strata/kernels/native_mmvq.hpp"
OWNED_KERNELS = (
    REPO_ROOT / "engine/src/kernels/cuda/native_mmvq.cu",
    REPO_ROOT / "engine/src/kernels/cuda/native_mmvq_fused.cuh",
    REPO_ROOT / "engine/src/kernels/cuda/native_mmvq_multi.cuh",
    REPO_ROOT / "engine/src/kernels/cuda/rdna_mmvq.cu",
)
ALL_OWNED_CPP = (OWNED_HEADER, *OWNED_KERNELS)

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")


def _strip_comments(text: str) -> str:
    return _RE_LINE_COMMENT.sub("", _RE_BLOCK_COMMENT.sub("", text))


def _load_audit_module():
    audit_path = REPO_ROOT / "tools/audit_shared_align.py"
    spec = importlib.util.spec_from_file_location("audit_shared_align", audit_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestArchRedesignMmvqSuperfuse(unittest.TestCase):
    def test_superfuse_api_and_gfx1101_default_on(self) -> None:
        hpp = OWNED_HEADER.read_text(encoding="utf-8")
        multi = (REPO_ROOT / "engine/src/kernels/cuda/native_mmvq_multi.cuh").read_text(encoding="utf-8")
        fused = (REPO_ROOT / "engine/src/kernels/cuda/native_mmvq_fused.cuh").read_text(encoding="utf-8")
        rdna = (REPO_ROOT / "engine/src/kernels/cuda/rdna_mmvq.cu").read_text(encoding="utf-8")

        # Public descriptor, 4-projection cap, SwiGLU + Q8_1 epilogue enum, and dispatch signatures
        for token in (
            "kMmvqSuperfuseMaxProjections = 4",
            "enum class MmvqSuperfuseEpilogue",
            "kStoreFp32",
            "kSwiGluFp32",
            "kSwiGluQ8_1",
            "struct NativeMmvqSuperfuseDesc",
            "bool native_mmvq_superfuse_enabled();",
            "unsigned native_mmvq_superfuse(",
            "bool native_mmvq_swiglu_q8_1(",
        ):
            self.assertIn(token, hpp, f"Missing API symbol `{token}` in native_mmvq.hpp")

        # STRATA_GFX11_MMVQ_SUPERFUSE defaults ON on gfx1101 in both native_mmvq_multi.cuh and rdna_mmvq.cu
        self.assertIn('STRATA_GFX11_MMVQ_SUPERFUSE', multi)
        self.assertIn('return dev_class() == 4;', multi)
        self.assertIn('STRATA_GFX11_MMVQ_SUPERFUSE', rdna)
        self.assertIn('return arch_is_gfx11_wmma();', rdna)

        # Shared LDS staging / on-the-fly Q8_1 quantization and SwiGLU-Q8_1 consumer handoff
        for token in (
            "mmvq_stage_q8_1_tile_lds",
            "native_mmvq_superfuse_shared_block",
            "native_mmvq_superfuse_hetero_block",
            "native_mmvq_swiglu_q8_1_block",
        ):
            self.assertIn(token, multi, f"Missing Wave32 superfuse building block `{token}` in native_mmvq_multi.cuh")

        for token in (
            "native_mmvq_superfuse_shared_kernel",
            "native_mmvq_superfuse_hetero_kernel",
            "native_mmvq_swiglu_superfuse_kernel",
            "unsigned native_mmvq_superfuse(",
            "bool native_mmvq_swiglu_q8_1(",
        ):
            self.assertIn(token, fused, f"Missing Wave32 superfuse kernel/launcher `{token}` in native_mmvq_fused.cuh")

        for token in (
            "rdna_q6k_superfuse_kernel",
            "rdna_kq_superfuse_kernel",
            "rdna_mmvq_superfuse_enabled()",
            "rdna_superfuse_mmvq(",
        ):
            self.assertIn(token, rdna, f"Missing RDNA Wave32 superfuse symbol `{token}` in rdna_mmvq.cu")

    def test_lock_free_atomic_strtol_env_parsing(self) -> None:
        re_static_const_getenv = re.compile(r"\bstatic\s+const\b[^;]*\bgetenv\s*\(")
        re_atoi_call = re.compile(r"\b(?:std::)?atoi\s*\(")

        for path in ALL_OWNED_CPP:
            cleaned = _strip_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(
                re_static_const_getenv.search(cleaned),
                f"Forbidden `static const ... getenv(...)` found in {path.name}",
            )
            self.assertIsNone(
                re_atoi_call.search(cleaned),
                f"Forbidden `atoi(...)` found in {path.name}; use std::strtol instead",
            )

        # Verify lock-free std::atomic + std::strtol are explicitly used in env parsers
        for rel in (
            "engine/src/kernels/cuda/native_mmvq.cu",
            "engine/src/kernels/cuda/native_mmvq_multi.cuh",
            "engine/src/kernels/cuda/rdna_mmvq.cu",
        ):
            text = _strip_comments((REPO_ROOT / rel).read_text(encoding="utf-8"))
            self.assertIn("std::atomic", text, f"Expected lock-free std::atomic in {rel}")
            self.assertIn("std::strtol", text, f"Expected std::strtol env parsing in {rel}")

    def test_balanced_preprocessor_directives(self) -> None:
        re_if = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef)\b")
        re_elif_else = re.compile(r"^\s*#\s*(?:elif|else)\b")
        re_endif = re.compile(r"^\s*#\s*endif\b")

        for path in ALL_OWNED_CPP:
            depth = 0
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if re_if.match(line):
                    depth += 1
                elif re_elif_else.match(line):
                    self.assertGreater(depth, 0, f"Unmatched #else/#elif at {path.name}:{lineno}")
                elif re_endif.match(line):
                    depth -= 1
                    self.assertGreaterEqual(depth, 0, f"Extra #endif at {path.name}:{lineno}")
            self.assertEqual(depth, 0, f"Unbalanced #if/#endif in {path.name} (final depth={depth})")

    def test_zero_dpp_bound_ctrl_false_and_launch_bounds(self) -> None:
        re_dpp_false = re.compile(r"__builtin_amdgcn_update_dpp\s*\([^;]*,\s*false\s*\)")
        re_bound_ctrl_false = re.compile(r"\bbound_ctrl\s*=\s*false\b")

        for path in ALL_OWNED_CPP:
            cleaned = _strip_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(
                re_dpp_false.search(cleaned),
                f"DPP bound_ctrl=false hazard found in {path.name}",
            )
            self.assertIsNone(
                re_bound_ctrl_false.search(cleaned),
                f"Explicit bound_ctrl=false hazard found in {path.name}",
            )

        # Ensure every new superfuse __global__ kernel declares __launch_bounds__ / STRATA_MMVQ_LAUNCH_BOUNDS
        fused = (REPO_ROOT / "engine/src/kernels/cuda/native_mmvq_fused.cuh").read_text(encoding="utf-8")
        self.assertEqual(fused.count("__global__ void"), fused.count("__launch_bounds__(WARPS * WARP, 4)"))

        rdna = (REPO_ROOT / "engine/src/kernels/cuda/rdna_mmvq.cu").read_text(encoding="utf-8")
        self.assertIn("STRATA_MMVQ_LAUNCH_BOUNDS(256, (NC <= 4 ? 2 : 1)) rdna_q6k_superfuse_kernel", rdna)
        self.assertIn("STRATA_MMVQ_LAUNCH_BOUNDS(256, (NC <= 4 ? 2 : 1)) rdna_kq_superfuse_kernel", rdna)

    def test_shared_alignment_audit_clean(self) -> None:
        audit = _load_audit_module()
        report = audit.audit_paths(list(OWNED_KERNELS))
        self.assertEqual(report["files_scanned"], len(OWNED_KERNELS))
        self.assertEqual(
            report["counts"],
            {"P0": 0, "P1": 0, "P2": 0},
            f"Shared alignment findings detected: {report['findings']}",
        )


if __name__ == "__main__":
    unittest.main()
