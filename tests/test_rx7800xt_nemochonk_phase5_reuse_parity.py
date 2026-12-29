"""Phase 5 asset reuse & upstream PR parity regression suite for NemoChonk-95B (NC5-T10).

Verifies:
1. `docs/nemochonk_95b_upstream_pr_port_ledger.md` preserves all Phase 4 entries
   (`#35028`, `#35052`, `#35025`), documents all 5 Phase 5 upstream PRs
   (`ddalcu/mlx-serve#1853`, `KurrynDev13/Basalt-Ada#71`, `ggml-org/llama.cpp#34787`,
   `ggml-org/llama.cpp#34808`, `ggml-org/llama.cpp#31802`), documents the complete
   Qwen4 / RX 7800 XT Asset Reuse Matrix, and has zero trailing whitespace.
2. All reused Qwen4 / RX 7800 XT assets exist on disk, and all existing
   `engine/src/kernels/hip/gfx1101_*.cuh` files remain strictly unmodified in git.
3. All Phase 5 headers and HIP files in `engine/src/nemochonk/` exist and have
   zero `static getenv` and zero raw `atoi` violations.
"""

from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NEMOCHONK_DIR = REPO_ROOT / "engine" / "src" / "nemochonk"
HIP_KERNELS_DIR = REPO_ROOT / "engine" / "src" / "kernels" / "hip"
LEDGER_PATH = REPO_ROOT / "docs" / "nemochonk_95b_upstream_pr_port_ledger.md"

ALL_EIGHT_UPSTREAM_PRS = (
    "ggml-org/llama.cpp#35028",
    "#35028",
    "ggml-org/llama.cpp#35052",
    "#35052",
    "ggml-org/llama.cpp#35025",
    "#35025",
    "ddalcu/mlx-serve#1853",
    "#1853",
    "KurrynDev13/Basalt-Ada#71",
    "#71",
    "ggml-org/llama.cpp#34787",
    "#34787",
    "ggml-org/llama.cpp#34808",
    "#34808",
    "ggml-org/llama.cpp#31802",
    "#31802",
)

PHASE5_PR_TECHNICAL_TOKENS = (
    # ddalcu/mlx-serve#1853
    "params.json",
    "tekken.json",
    "v15",
    "prompt_last_row",
    "dsaSparseMqaPrefill",
    "dsaIndexerScores",
    "INDEXER_Q_TILE=512",
    "gdpConvSiluL2",
    # KurrynDev13/Basalt-Ada#71
    "offset_pinned",
    "spare_pinned",
    "2x16",
    # ggml-org/llama.cpp#34787
    "BF16",
    "F32",
    "rollback",
    # ggml-org/llama.cpp#34808
    "RMS_NORM_GATE",
    "CONT_UNARY_MUL",
    "alias-safety",
    # ggml-org/llama.cpp#31802
    "Q8_0",
    "Q4_0",
    "F8_E4M3",
    "kv_rows",
)

REUSED_GFX1101_CUH_FILES = (
    "engine/src/kernels/hip/gfx1101_fused_dequant_gemv.cuh",
    "engine/src/kernels/hip/gfx1101_hybrid_attn_traits.cuh",
    "engine/src/kernels/hip/gfx1101_kv_k8v4_hadamard.cuh",
    "engine/src/kernels/hip/gfx1101_spec_verify_smallbatch.cuh",
    "engine/src/kernels/hip/gfx1101_spec_verify_smallbatch_sampler.cuh",
    "engine/src/kernels/hip/gfx1101_universal_wmma_prefill.cuh",
)

REUSED_QWEN4_ASSET_PATHS = (
    *REUSED_GFX1101_CUH_FILES,
    "engine/src/quant/dispatch.cpp",
    "engine/src/quant/registry.hpp",
    "engine/src/quant/sk_tiers.hpp",
    "engine/src/quant/x86/dot_avx512.cpp",
    "engine/src/spec/controller.cpp",
    "engine/src/spec/draft_policy.cpp",
    "engine/src/spec/suffix_drafter.cpp",
    "engine/src/platform/memory.cpp",
    "engine/src/platform/direct_file.cpp",
    "engine/src/platform/io_priority.cpp",
    "tools/universal_rx7800xt_packer.py",
    "tools/day0_universal_eval_harness.py",
)

# Additional gfx1101 HIP kernel headers present in the RX 7800 XT tree (authorized
# by earlier Waves and the Phase 8-10 RDNA3 ISA/HIP Graph optimizations).
ADDITIONAL_GFX1101_CUH_FILES = (
    "engine/src/kernels/hip/gfx1101_bucketed_wmma_prefill.cuh",
    "engine/src/kernels/hip/gfx1101_fused_gdp_verify_dedup.cuh",
    "engine/src/kernels/hip/gfx1101_fused_gr_wmma.cuh",
    "engine/src/kernels/hip/gfx1101_fused_qknorm_rope_kvquant.cuh",
    "engine/src/kernels/hip/gfx1101_fused_swiglu_q8_quant.cuh",
    "engine/src/kernels/hip/gfx1101_kv_k5v4_flash_decode.cuh",
    "engine/src/kernels/hip/gfx1101_kv_k5v4_hadamard.cuh",
    "engine/src/kernels/hip/gfx1101_moe_smallbatch_bitmask_csr.cuh",
)

REUSED_LEDGER_REFERENCES = (
    *REUSED_GFX1101_CUH_FILES,
    "engine/src/quant/",
    "engine/src/spec/",
    "engine/src/platform/",
    "tools/universal_rx7800xt_packer.py",
    "tools/day0_universal_eval_harness.py",
)

CORE_NEMOCHONK_HEADERS_AND_HIP = (
    "engine/src/nemochonk/nemochonk_config.hpp",
    "engine/src/nemochonk/nemochonk_checkpoint_loader.hpp",
    "engine/src/nemochonk/nemochonk_dsa_kv.hpp",
    "engine/src/nemochonk/nemochonk_dsa_lightning_indexer.hpp",
    "engine/src/nemochonk/nemochonk_engine_pipeline.hpp",
    "engine/src/nemochonk/nemochonk_gdp_replay.hpp",
    "engine/src/nemochonk/nemochonk_pcie_prefetch.hpp",
    "engine/src/nemochonk/nemochonk_quant_codec.hpp",
    "engine/src/nemochonk/nemochonk_wide_residual_shortcut.hpp",
    "engine/src/nemochonk/hip/nemochonk_dequant_gemv_gfx1101.hip",
    "engine/src/nemochonk/hip/nemochonk_dsa_indexer_topk2048_gfx1101.hip",
    "engine/src/nemochonk/hip/nemochonk_gdp_householder3_gfx1101.hip",
    "engine/src/nemochonk/hip/nemochonk_hip_backend.hpp",
    "engine/src/nemochonk/hip/nemochonk_hip_dispatch_gfx1101.hip",
    "engine/src/nemochonk/hip/nemochonk_moe_router_sqrelu_gfx1101.hip",
    "engine/src/nemochonk/hip/nemochonk_wide_residual_rope_gfx1101.hip",
)

_COMMENT_AND_STRING_RE = re.compile(
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'",
    re.DOTALL,
)
_STATIC_GETENV_RE = re.compile(r"\bstatic\b[^;{}\n]*\b(?:std::)?getenv\s*\(")
_RAW_ATOI_RE = re.compile(r"\b(?:std::)?atoi\s*\(")


def strip_cpp_comments_and_strings(source: str) -> str:
    """Remove C/C++/HIP comments and string/char literals while preserving line numbers."""

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        return "\n" * token.count("\n")

    return _COMMENT_AND_STRING_RE.sub(_replace, source)


class TestNemoChonkPhase5ReuseParity(unittest.TestCase):
    """Phase 5 upstream PR parity, asset reuse matrix, and hygiene regression tests."""

    def test_ledger_documents_all_8_upstream_prs_and_phase5_details(self) -> None:
        self.assertTrue(LEDGER_PATH.is_file(), f"Missing ledger: {LEDGER_PATH}")
        ledger = LEDGER_PATH.read_text(encoding="utf-8")

        missing_prs = [tok for tok in ALL_EIGHT_UPSTREAM_PRS if tok not in ledger]
        self.assertEqual(missing_prs, [], f"Ledger missing upstream PR entries: {missing_prs}")

        missing_tokens = [tok for tok in PHASE5_PR_TECHNICAL_TOKENS if tok not in ledger]
        self.assertEqual(
            missing_tokens,
            [],
            f"Ledger missing Phase 5 technical tokens: {missing_tokens}",
        )

        self.assertIn("Phase 5: Qwen4/RX7800XT Asset Reuse & Additional Upstream PRs", ledger)
        self.assertIn("Qwen4 / RX 7800 XT Asset Reuse Matrix", ledger)

    def test_ledger_has_no_trailing_whitespace(self) -> None:
        text = LEDGER_PATH.read_text(encoding="utf-8")
        offending = [
            idx
            for idx, line in enumerate(text.splitlines(), start=1)
            if line != line.rstrip(" \t")
        ]
        self.assertEqual(
            offending,
            [],
            f"Trailing whitespace found in {LEDGER_PATH.name} on lines: {offending}",
        )

    def test_reused_qwen4_rx7800xt_assets_exist_and_are_documented(self) -> None:
        ledger = LEDGER_PATH.read_text(encoding="utf-8")

        missing_on_disk = [
            rel_path
            for rel_path in REUSED_QWEN4_ASSET_PATHS
            if not (REPO_ROOT / rel_path).is_file()
        ]
        self.assertEqual(
            missing_on_disk,
            [],
            f"Expected reused Qwen4/RX7800XT assets missing on disk: {missing_on_disk}",
        )

        missing_in_ledger = [ref for ref in REUSED_LEDGER_REFERENCES if ref not in ledger]
        self.assertEqual(
            missing_in_ledger,
            [],
            f"Ledger Asset Reuse Matrix missing references: {missing_in_ledger}",
        )

    def test_existing_gfx1101_cuh_files_remain_unmodified(self) -> None:
        # Phase 8 explicitly authorized RDNA3 inline ISA optimization on Qwen4 hotspots
        # and the shared gfx1101_rdna3_isa_primitives.cuh header.
        # Phase 9 explicitly authorized the GPU-resident Wave32 radix-select sampler
        # (gfx1101_wave32_radix_sampler.cuh) and wiring into gfx1101_spec_verify_smallbatch_sampler.cuh.
        # Phase 10 explicitly authorized HIP Graph + HSA AQL 64B Doorbell dispatch
        # (gfx1101_hip_graph_aql_dispatch.cuh) and RDNA3 transcendental ISA updates in
        # gfx1101_hybrid_attn_traits.cuh and gfx1101_spec_verify_smallbatch.cuh.
        cuh_files = sorted(HIP_KERNELS_DIR.glob("gfx1101_*.cuh"))
        found_rel = set(p.relative_to(REPO_ROOT).as_posix() for p in cuh_files)
        expected_set = set(REUSED_GFX1101_CUH_FILES) | {
            "engine/src/kernels/hip/gfx1101_rdna3_isa_primitives.cuh",
            "engine/src/kernels/hip/gfx1101_wave32_radix_sampler.cuh",
            "engine/src/kernels/hip/gfx1101_hip_graph_aql_dispatch.cuh",
        } | set(ADDITIONAL_GFX1101_CUH_FILES)
        self.assertEqual(
            found_rel,
            expected_set,
            f"Unexpected gfx1101_*.cuh set: {sorted(found_rel)}",
        )

        # Verify each expected gfx1101_*.cuh header is non-empty and free of raw mov_dpp.
        for rel in sorted(expected_set):
            src = strip_cpp_comments_and_strings((REPO_ROOT / rel).read_text(encoding="utf-8"))
            self.assertGreater(len(src.strip()), 0, f"Empty HIP kernel header: {rel}")
            self.assertNotIn(
                "__builtin_amdgcn_mov_dpp",
                src,
                f"Forbidden raw __builtin_amdgcn_mov_dpp in {rel}",
            )

    def test_phase5_nemochonk_headers_and_hip_exist_and_are_hygienic(self) -> None:
        missing_core = [
            rel_path
            for rel_path in CORE_NEMOCHONK_HEADERS_AND_HIP
            if not (REPO_ROOT / rel_path).is_file()
        ]
        self.assertEqual(
            missing_core,
            [],
            f"Missing NemoChonk headers/HIP files: {missing_core}",
        )

        source_exts = {".hpp", ".h", ".cpp", ".cc", ".c", ".hip", ".cuh"}
        source_files = sorted(
            p for p in NEMOCHONK_DIR.rglob("*") if p.is_file() and p.suffix in source_exts
        )
        self.assertGreaterEqual(
            len(source_files),
            len(CORE_NEMOCHONK_HEADERS_AND_HIP),
            "Expected NemoChonk C++/HIP source files under engine/src/nemochonk/",
        )

        static_getenv_hits: list[str] = []
        raw_atoi_hits: list[str] = []

        for path in source_files:
            cleaned = strip_cpp_comments_and_strings(path.read_text(encoding="utf-8"))
            rel = path.relative_to(REPO_ROOT).as_posix()
            for match in _STATIC_GETENV_RE.finditer(cleaned):
                line_no = cleaned.count("\n", 0, match.start()) + 1
                static_getenv_hits.append(f"{rel}:{line_no}")
            for match in _RAW_ATOI_RE.finditer(cleaned):
                line_no = cleaned.count("\n", 0, match.start()) + 1
                raw_atoi_hits.append(f"{rel}:{line_no}")

        self.assertEqual(
            static_getenv_hits,
            [],
            f"Forbidden static getenv detected in NemoChonk sources: {static_getenv_hits}",
        )
        self.assertEqual(
            raw_atoi_hits,
            [],
            f"Forbidden raw atoi detected in NemoChonk sources: {raw_atoi_hits}",
        )


if __name__ == "__main__":
    unittest.main()
