"""Phase 7 final structural parity, gfx1101 HIP roofline, C++ hygiene, PR ledger,
script syntax, live runner, and Lean 4 formal proof audit suite.

Verifies:
1. All 12 `engine/src/nemochonk/hip/*.hip` files exist, contain zero raw
   `__builtin_amdgcn_mov_dpp` invocations, and pass
   `tools/audit_rdna3_roofline.py --fail-on P2`.
2. Zero `static getenv`, zero raw `atoi`, and zero raw `__builtin_amdgcn_mov_dpp`
   across all `engine/src/nemochonk/**/*.{hpp,h,cpp,cc,c,hip,cuh}` sources.
3. All 22 upstream PR IDs (Phase 4: 3, Phase 5: 5, Phase 6: 9, Phase 7: 5) are
   recorded in `docs/nemochonk_95b_upstream_pr_port_ledger.md`.
4. `bash -n` syntax validation passes on both setup and fetch scripts
   (`scripts/nemochonk_95b_rocm102_setup.sh` and
   `scripts/nemochonk_95b_gguf_fetch_and_bench.sh`), plus the Strata Desktop
   launcher (`scripts/nemochonk_95b_strata_desktop_launch.sh`).
5. `tools/nemochonk_day0_live_runner.py` is present and valid Python syntax.
6. `proofs/lean/NemoChonkProofs.lean` contains `>= 102` theorems with zero
   `sorry`, `axiom`, `admit`, or external `import`.
"""

from __future__ import annotations

import py_compile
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
LEAN_PROOFS_PATH = REPO_ROOT / "proofs" / "lean" / "NemoChonkProofs.lean"
DAY0_LIVE_RUNNER_PATH = REPO_ROOT / "tools" / "nemochonk_day0_live_runner.py"

REQUIRED_12_HIP_FILES = (
    "nemochonk_dequant_gemv_gfx1101.hip",
    "nemochonk_dsa_gfx11_splitk_topk_safe_gfx1101.hip",
    "nemochonk_dsa_indexer_topk2048_gfx1101.hip",
    "nemochonk_dsa_prefill_fused_gfx1101.hip",
    "nemochonk_gdp_bf16_gated_norm_gfx1101.hip",
    "nemochonk_gdp_fused_gates_decode_gfx1101.hip",
    "nemochonk_gdp_householder3_gfx1101.hip",
    "nemochonk_gdp_wmma_chunk_prefill_gfx1101.hip",
    "nemochonk_hip_dispatch_gfx1101.hip",
    "nemochonk_moe_router_sqrelu_gfx1101.hip",
    "nemochonk_moe_wmma_mxfp4_rdna3_gfx1101.hip",
    "nemochonk_wide_residual_rope_gfx1101.hip",
)

ALL_22_UPSTREAM_PR_IDS = (
    # Phase 4 — ggml-org/llama.cpp (3)
    "35028",
    "35052",
    "35025",
    # Phase 5 — mlx-serve, Basalt-Ada, llama.cpp (5)
    "1853",
    "71",
    "34787",
    "34808",
    "31802",
    # Phase 6 — vllm-project/vllm (9)
    "59628",
    "75369",
    "75372",
    "75400",
    "75326",
    "74749",
    "75378",
    "75390",
    "69176",
    # Phase 7 — Mistral5 & vllm-project/vllm RDNA3 WMMA (5)
    "21",
    "15",
    "13",
    "68201",
    "69480",
)

REQUIRED_SHELL_SCRIPTS = (
    "scripts/nemochonk_95b_rocm102_setup.sh",
    "scripts/nemochonk_95b_gguf_fetch_and_bench.sh",
    "scripts/nemochonk_95b_strata_desktop_launch.sh",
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


def strip_lean_comments(source: str) -> str:
    """Remove Lean 4 block and line comments."""
    out = re.sub(r"/-.*?-/", "", source, flags=re.DOTALL)
    out = re.sub(r"--[^\n]*", "", out)
    return out


class TestNemoChonkPhase7FinalParity(unittest.TestCase):
    """Phase 7 final parity audit across HIP kernels, C++ hygiene, ledger, scripts, runner, and Lean 4."""

    def test_all_12_hip_files_present_and_pass_roofline_audit(self) -> None:
        missing = [
            name
            for name in REQUIRED_12_HIP_FILES
            if not (NEMOCHONK_HIP_DIR / name).is_file()
        ]
        self.assertEqual(
            missing,
            [],
            f"Missing Phase 7 NemoChonk HIP files in {NEMOCHONK_HIP_DIR}: {missing}",
        )

        hip_files = sorted(NEMOCHONK_HIP_DIR.glob("*.hip"))
        self.assertGreaterEqual(
            len(hip_files),
            12,
            f"Expected at least 12 HIP files in {NEMOCHONK_HIP_DIR}, found {len(hip_files)}",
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

    def test_zero_static_getenv_raw_atoi_and_raw_mov_dpp_across_nemochonk(self) -> None:
        source_exts = {".hpp", ".h", ".cpp", ".cc", ".c", ".hip", ".cuh"}
        source_files = sorted(
            p for p in NEMOCHONK_DIR.rglob("*") if p.is_file() and p.suffix in source_exts
        )
        self.assertGreaterEqual(
            len(source_files),
            12,
            "Expected NemoChonk C++/HIP source files under engine/src/nemochonk/",
        )

        static_getenv_hits: list[str] = []
        raw_atoi_hits: list[str] = []
        raw_mov_dpp_hits: list[str] = []

        for path in source_files:
            cleaned = strip_cpp_comments_and_strings(path.read_text(encoding="utf-8"))
            rel = path.relative_to(REPO_ROOT).as_posix()
            for match in _STATIC_GETENV_RE.finditer(cleaned):
                line_no = cleaned.count("\n", 0, match.start()) + 1
                static_getenv_hits.append(f"{rel}:{line_no}")
            for match in _RAW_ATOI_RE.finditer(cleaned):
                line_no = cleaned.count("\n", 0, match.start()) + 1
                raw_atoi_hits.append(f"{rel}:{line_no}")
            for match in _RAW_MOV_DPP_RE.finditer(cleaned):
                line_no = cleaned.count("\n", 0, match.start()) + 1
                raw_mov_dpp_hits.append(f"{rel}:{line_no}")

        self.assertEqual(
            static_getenv_hits,
            [],
            f"Forbidden static getenv detected in engine/src/nemochonk/: {static_getenv_hits}",
        )
        self.assertEqual(
            raw_atoi_hits,
            [],
            f"Forbidden raw atoi detected in engine/src/nemochonk/: {raw_atoi_hits}",
        )
        self.assertEqual(
            raw_mov_dpp_hits,
            [],
            f"Forbidden raw __builtin_amdgcn_mov_dpp detected in engine/src/nemochonk/: {raw_mov_dpp_hits}",
        )

    def test_ledger_records_all_22_upstream_pr_ids(self) -> None:
        self.assertEqual(len(ALL_22_UPSTREAM_PR_IDS), 22)
        self.assertTrue(LEDGER_PATH.is_file(), f"Missing ledger: {LEDGER_PATH}")
        ledger = LEDGER_PATH.read_text(encoding="utf-8")

        missing_prs = [
            pr_id
            for pr_id in ALL_22_UPSTREAM_PR_IDS
            if not re.search(rf"#{re.escape(pr_id)}\b", ledger)
        ]
        self.assertEqual(
            missing_prs,
            [],
            f"Ledger missing upstream PR IDs (expected all 22): {missing_prs}",
        )

    def test_setup_and_fetch_scripts_pass_bash_n(self) -> None:
        for rel_path in REQUIRED_SHELL_SCRIPTS:
            script_path = REPO_ROOT / rel_path
            self.assertTrue(script_path.is_file(), f"Missing shell script: {rel_path}")
            proc = subprocess.run(
                ["bash", "-n", str(script_path)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"bash -n failed for {rel_path} (rc={proc.returncode}):\n{proc.stderr}",
            )

    def test_day0_live_runner_present_and_compiles(self) -> None:
        self.assertTrue(
            DAY0_LIVE_RUNNER_PATH.is_file(),
            f"Missing Day-0 live runner: {DAY0_LIVE_RUNNER_PATH}",
        )
        py_compile.compile(str(DAY0_LIVE_RUNNER_PATH), doraise=True)

    def test_lean4_proofs_have_at_least_102_theorems_and_zero_sorry_axiom(self) -> None:
        self.assertTrue(LEAN_PROOFS_PATH.is_file(), f"Missing Lean 4 proofs: {LEAN_PROOFS_PATH}")
        code = strip_lean_comments(LEAN_PROOFS_PATH.read_text(encoding="utf-8"))
        for forbidden in (r"\bsorry\b", r"\baxiom\b", r"\badmit\b", r"^\s*import\b"):
            self.assertIsNone(
                re.search(forbidden, code, flags=re.MULTILINE),
                f"Forbidden Lean 4 construct {forbidden!r} found in {LEAN_PROOFS_PATH}",
            )
        declared = re.findall(r"\btheorem\s+([A-Za-z0-9_']+)", code)
        self.assertGreaterEqual(
            len(declared),
            102,
            f"Expected at least 102 theorems in {LEAN_PROOFS_PATH}, found {len(declared)}",
        )


if __name__ == "__main__":
    unittest.main()
