#!/usr/bin/env python3
"""Hardware-free regression tests for Lane 9: gfx1101 Wave32 Router/QSA & Target LM Head overhaul.

Verifies:
  (a) Fused BF16 dwordx4 router GEMV + direct Top-K and split-K LM head descriptors/paths
  (b) Lock-free std::atomic + std::strtol env parsing (no static const getenv, no std::atoi)
  (c) Balanced #if/#ifdef/#ifndef/#endif preprocessor blocks across all owned files
  (d) Zero __builtin_amdgcn_update_dpp(..., bound_ctrl=false) hazards
  (e) tools/audit_shared_align.py reports P0=0 P1=0 P2=0
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
OWNED_CPP_FILES = [
    REPO_ROOT / "engine/include/strata/kernels/bf16_gemv.hpp",
    REPO_ROOT / "engine/src/kernels/cuda/bf16_gemv.cu",
    REPO_ROOT / "engine/src/kernels/cuda/native_router.cu",
    REPO_ROOT / "engine/include/strata/core/native_head.hpp",
    REPO_ROOT / "engine/src/core/native_head.cpp",
]
AUDIT_CUDA_FILES = [
    REPO_ROOT / "engine/src/kernels/cuda/bf16_gemv.cu",
    REPO_ROOT / "engine/src/kernels/cuda/native_router.cu",
]

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")
_RE_PP_DIRECTIVE = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b")
_RE_STATIC_CONST_GETENV = re.compile(r"\bstatic\s+const\b[^;\n]*\bstd::getenv\s*\(")
_RE_ATOI_CALL = re.compile(r"\bstd::atoi\s*\(")
_RE_UPDATE_DPP_START = re.compile(r"__builtin_amdgcn_update_dpp\s*\(")


def _strip_comments(text: str) -> str:
    return _RE_LINE_COMMENT.sub("", _RE_BLOCK_COMMENT.sub("", text))


def _extract_balanced_call_args(text: str, open_paren_idx: int) -> list[str]:
    depth = 1
    args: list[str] = []
    cur: list[str] = []
    i = open_paren_idx + 1
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth -= 1
            if depth == 0:
                args.append("".join(cur).strip())
            else:
                cur.append(ch)
        elif ch == "," and depth == 1:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    return args


def _check_balanced_pp(text: str, label: str) -> None:
    depth = 0
    for lineno, line in enumerate(text.splitlines(), start=1):
        m = _RE_PP_DIRECTIVE.match(line)
        if not m:
            continue
        kw = m.group(1)
        if kw in ("if", "ifdef", "ifndef"):
            depth += 1
        elif kw in ("elif", "else"):
            if depth <= 0:
                raise AssertionError(f"{label}:{lineno}: #{kw} without matching #if")
        elif kw == "endif":
            depth -= 1
            if depth < 0:
                raise AssertionError(f"{label}:{lineno}: unmatched #endif")
    if depth != 0:
        raise AssertionError(f"{label}: unbalanced preprocessor directives (remaining depth={depth})")


class TestArchRedesignRouterLmHead(unittest.TestCase):
    def test_a_fused_router_gemv_descriptors_and_paths(self) -> None:
        hdr = (REPO_ROOT / "engine/include/strata/kernels/bf16_gemv.hpp").read_text(encoding="utf-8")
        cu_bf16 = (REPO_ROOT / "engine/src/kernels/cuda/bf16_gemv.cu").read_text(encoding="utf-8")
        cu_router = (REPO_ROOT / "engine/src/kernels/cuda/native_router.cu").read_text(encoding="utf-8")

        for sym in (
            "gfx11_fused_router_gemv_enabled",
            "gfx11_fused_router_gemv_set_override",
            "struct Gfx11FusedRouterGemvDesc",
            "plan_gfx11_fused_router_gemv",
            "bf16_gemv_multi_row_u4",
            "bf16_gemv_bf16_router_topk_fused",
            "bf16_gemv_fp32_router_topk_fused",
            "reduce_partial_argmax_slices",
        ):
            self.assertIn(sym, hdr, f"Missing symbol {sym} in bf16_gemv.hpp")

        self.assertIn("STRATA_GFX11_FUSED_ROUTER_GEMV", cu_bf16)
        self.assertIn("bf16_gemv_multi_row_u4_kernel", cu_bf16)
        self.assertIn("bf16_gemv_bf16_router_topk_fused_kernel", cu_bf16)
        self.assertIn("reduce_partial_argmax_slices_kernel", cu_bf16)
        self.assertIn("__shared__ __align__(16) float smem_logits[NE];", cu_bf16)
        self.assertIn("dot_bf16_u4", cu_bf16)

        self.assertIn("bf16_gemv_fp32_router_topk_fused_k", cu_router)
        self.assertIn("bf16_gemv_fp32_router_topk_fused(", cu_router)
        self.assertIn("dot_f32_bf16_u4", cu_router)
        self.assertIn("__shared__ __align__(16) float smem_logits[NE];", cu_router)
        # Preserve existing PR19 W3 router invariants
        for sym in ("route_warp_impl", "warp_argmax_xor", "warp_argmax_down", "isfinite(v)"):
            self.assertIn(sym, cu_router, f"Missing invariant {sym} in native_router.cu")

    def test_a_split_k_lmhead_descriptors_and_paths(self) -> None:
        hdr = (REPO_ROOT / "engine/include/strata/core/native_head.hpp").read_text(encoding="utf-8")
        cpp = (REPO_ROOT / "engine/src/core/native_head.cpp").read_text(encoding="utf-8")

        for sym in (
            "lm_head_split_topk_enabled",
            "set_lm_head_split_topk_override",
            "struct LmHeadSplitTopKPlan",
            "compute_lm_head_split_topk_plan",
            "plan_split_topk",
            "run_split_topk",
            "kSplitTopKTargetSliceRows",
            "kMaxSplitTopKSlices",
        ):
            self.assertIn(sym, hdr, f"Missing symbol {sym} in native_head.hpp")

        self.assertIn("STRATA_GFX11_LMHEAD_SPLIT_TOPK", cpp)
        self.assertIn("argmax_rows_val_idx", cpp)
        self.assertIn("reduce_partial_argmax_slices", cpp)
        self.assertIn("fallback_logits", cpp)
        self.assertIn("run_batch(mixed, fallback_logits, n_tok, stream, err)", cpp)

        # Reference math check for Swift 248,320 vocab, n_tok=4
        n_vocab = 248320
        n_tok = 4
        target_rows = 32768
        slices = math.ceil(n_vocab / target_rows)
        self.assertEqual(slices, 8)
        tile_bytes = target_rows * n_tok * 4
        full_bytes = n_vocab * n_tok * 4
        self.assertEqual(tile_bytes, 512 * 1024)
        self.assertLess(tile_bytes, full_bytes // 4)

    def test_b_lock_free_atomic_strtol_env_parsing(self) -> None:
        cu_bf16 = (REPO_ROOT / "engine/src/kernels/cuda/bf16_gemv.cu").read_text(encoding="utf-8")
        cpp_head = (REPO_ROOT / "engine/src/core/native_head.cpp").read_text(encoding="utf-8")

        self.assertIn("std::atomic<int>", cu_bf16)
        self.assertIn("std::strtol(", cu_bf16)
        self.assertIn("STRATA_GFX11_FUSED_ROUTER_GEMV", cu_bf16)

        self.assertIn("std::atomic<int>", cpp_head)
        self.assertIn("std::strtol(", cpp_head)
        self.assertIn("STRATA_GFX11_LMHEAD_SPLIT_TOPK", cpp_head)

        for path in OWNED_CPP_FILES:
            cleaned = _strip_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(
                _RE_STATIC_CONST_GETENV.search(cleaned),
                f"Forbidden static const std::getenv cache found in {path.relative_to(REPO_ROOT)}",
            )
            self.assertIsNone(
                _RE_ATOI_CALL.search(cleaned),
                f"Forbidden std::atoi() call found in {path.relative_to(REPO_ROOT)}",
            )

    def test_c_balanced_preprocessor_blocks(self) -> None:
        for path in OWNED_CPP_FILES:
            text = _strip_comments(path.read_text(encoding="utf-8"))
            _check_balanced_pp(text, str(path.relative_to(REPO_ROOT)))

    def test_d_zero_dpp_bound_ctrl_false_hazards(self) -> None:
        dpp_calls = 0
        for path in AUDIT_CUDA_FILES:
            cleaned = _strip_comments(path.read_text(encoding="utf-8"))
            for match in _RE_UPDATE_DPP_START.finditer(cleaned):
                dpp_calls += 1
                args = _extract_balanced_call_args(cleaned, match.end() - 1)
                self.assertEqual(len(args), 6, f"Unexpected update_dpp arg count in {path.name}: {args}")
                self.assertEqual(
                    args[5],
                    "true",
                    f"DPP bound_ctrl=false hazard in {path.relative_to(REPO_ROOT)}: {args}",
                )
        self.assertGreater(dpp_calls, 0, "Expected at least one Wave32 __builtin_amdgcn_update_dpp call")

    def test_e_audit_shared_align_zero_findings(self) -> None:
        cmd = [
            sys.executable,
            str(REPO_ROOT / "tools/audit_shared_align.py"),
            "--fail-on",
            "P2",
            str(REPO_ROOT / "engine/src/kernels/cuda/bf16_gemv.cu"),
            str(REPO_ROOT / "engine/src/kernels/cuda/native_router.cu"),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(
            proc.returncode,
            0,
            f"audit_shared_align.py failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}",
        )
        self.assertIn("P0=0 P1=0 P2=0", proc.stdout)


if __name__ == "__main__":
    unittest.main()
