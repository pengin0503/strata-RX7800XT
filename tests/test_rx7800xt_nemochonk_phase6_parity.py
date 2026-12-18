"""Phase 6 vLLM PR parity, gfx1101 HIP roofline, and hygiene regression suite (NC6-T10).

Verifies:
1. All Phase 6 C++/HIP files exist under `engine/src/nemochonk/`:
   - `engine/src/nemochonk/hip/nemochonk_gdp_wmma_chunk_prefill_gfx1101.hip`
   - `engine/src/nemochonk/hip/nemochonk_dsa_gfx11_splitk_topk_safe_gfx1101.hip`
   - `engine/src/nemochonk/nemochonk_hisparse_host_kv.hpp`
   - `engine/src/nemochonk/nemochonk_snapshot_prefix_cache.hpp`
   - `engine/src/nemochonk/nemochonk_quant_draft_lm_head.hpp`
   - `engine/src/nemochonk/nemochonk_mall_64mib_residency.hpp`
   - `engine/src/nemochonk/nemochonk_direct_file_bridge.hpp`
2. All 10 `engine/src/nemochonk/hip/*.hip` files have zero raw
   `__builtin_amdgcn_mov_dpp` invocations and pass
   `tools/audit_rdna3_roofline.py --fail-on P2`.
3. Zero `static getenv` and zero raw `atoi` across all
   `engine/src/nemochonk/**/*.{hpp,cpp,hip}` sources.
4. All 9 Phase 6 vLLM PR numbers (`59628`, `75369`, `75372`, `75400`, `75326`,
   `74749`, `75378`, `75390`, `69176`) are recorded in
   `docs/nemochonk_95b_upstream_pr_port_ledger.md`.
"""

from __future__ import annotations

import re
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NEMOCHONK_DIR = REPO_ROOT / "engine" / "src" / "nemochonk"
NEMOCHONK_HIP_DIR = NEMOCHONK_DIR / "hip"
ROOFLINE_AUDITOR = REPO_ROOT / "tools" / "audit_rdna3_roofline.py"
LEDGER_PATH = REPO_ROOT / "docs" / "nemochonk_95b_upstream_pr_port_ledger.md"

PHASE6_REQUIRED_FILES = (
    "engine/src/nemochonk/hip/nemochonk_gdp_wmma_chunk_prefill_gfx1101.hip",
    "engine/src/nemochonk/hip/nemochonk_dsa_gfx11_splitk_topk_safe_gfx1101.hip",
    "engine/src/nemochonk/nemochonk_hisparse_host_kv.hpp",
    "engine/src/nemochonk/nemochonk_snapshot_prefix_cache.hpp",
    "engine/src/nemochonk/nemochonk_quant_draft_lm_head.hpp",
    "engine/src/nemochonk/nemochonk_mall_64mib_residency.hpp",
    "engine/src/nemochonk/nemochonk_direct_file_bridge.hpp",
)

PHASE6_VLLM_PR_NUMBERS = (
    "59628",
    "75369",
    "75372",
    "75400",
    "75326",
    "74749",
    "75378",
    "75390",
    "69176",
)

_COMMENT_AND_STRING_RE = re.compile(
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'",
    re.DOTALL,
)
_STATIC_GETENV_RE = re.compile(r"\bstatic\b[^;{}\n]*\b(?:std::)?getenv\s*\(")
_RAW_ATOI_RE = re.compile(r"\b(?:std::)?atoi\s*\(")
_RAW_MOV_DPP_RE = re.compile(r"\b__builtin_amdgcn_mov_dpp\b")


def strip_cpp_comments_and_strings(source: str) -> str:
    """Remove C/C++/HIP comments and string/char literals while preserving line numbers."""

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        return "\n" * token.count("\n")

    return _COMMENT_AND_STRING_RE.sub(_replace, source)


class TestNemoChonkPhase6Parity(unittest.TestCase):
    """Phase 6 file presence, HIP roofline/DPP safety, C++ hygiene, and PR ledger tests."""

    def test_phase6_cpp_and_hip_files_exist(self) -> None:
        missing = [
            rel_path
            for rel_path in PHASE6_REQUIRED_FILES
            if not (REPO_ROOT / rel_path).is_file()
        ]
        self.assertEqual(
            missing,
            [],
            f"Missing Phase 6 NemoChonk C++/HIP files: {missing}",
        )

    def test_all_10_hip_files_zero_raw_mov_dpp_and_pass_roofline_audit(self) -> None:
        hip_files = sorted(NEMOCHONK_HIP_DIR.glob("*.hip"))
        self.assertGreaterEqual(
            len(hip_files),
            10,
            f"Expected at least 10 HIP files in {NEMOCHONK_HIP_DIR}, found {len(hip_files)}",
        )

        mov_dpp_hits: list[str] = []
        for path in hip_files:
            cleaned = strip_cpp_comments_and_strings(path.read_text(encoding="utf-8"))
            rel = path.relative_to(REPO_ROOT).as_posix()
            for match in _RAW_MOV_DPP_RE.finditer(cleaned):
                line_no = cleaned.count("\n", 0, match.start()) + 1
                mov_dpp_hits.append(f"{rel}:{line_no}")

        self.assertEqual(
            mov_dpp_hits,
            [],
            f"Forbidden raw __builtin_amdgcn_mov_dpp found in NemoChonk HIP files: {mov_dpp_hits}",
        )

        self.assertTrue(ROOFLINE_AUDITOR.is_file(), f"Missing auditor: {ROOFLINE_AUDITOR}")
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOFLINE_AUDITOR),
                "--audit",
                *[str(p) for p in hip_files],
                "--fail-on",
                "P2",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(
            proc.returncode,
            0,
            (
                f"tools/audit_rdna3_roofline.py --fail-on P2 failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            ),
        )

    def test_zero_static_getenv_and_zero_raw_atoi_across_nemochonk_sources(self) -> None:
        source_exts = {".hpp", ".h", ".cpp", ".cc", ".c", ".hip", ".cuh"}
        source_files = sorted(
            p for p in NEMOCHONK_DIR.rglob("*") if p.is_file() and p.suffix in source_exts
        )
        self.assertGreaterEqual(
            len(source_files),
            len(PHASE6_REQUIRED_FILES),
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

    def test_ledger_records_all_9_phase6_vllm_prs(self) -> None:
        self.assertTrue(LEDGER_PATH.is_file(), f"Missing ledger: {LEDGER_PATH}")
        ledger = LEDGER_PATH.read_text(encoding="utf-8")

        missing_prs = [
            pr_num
            for pr_num in PHASE6_VLLM_PR_NUMBERS
            if not re.search(rf"(?:#|\b){re.escape(pr_num)}\b", ledger)
        ]
        self.assertEqual(
            missing_prs,
            [],
            f"Ledger missing Phase 6 vLLM PR numbers: {missing_prs}",
        )


if __name__ == "__main__":
    unittest.main()
