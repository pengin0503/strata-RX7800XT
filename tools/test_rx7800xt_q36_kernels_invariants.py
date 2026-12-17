#!/usr/bin/env python3
"""RX 7800 XT (gfx1101) static invariant suite for Qwen3.5/3.6 engine kernels.

Verifies R51 Stream 9 invariants across:
  - engine/src/qwen35/q36_engine_kernels_seq.cuh
  - engine/src/qwen35/q36_engine_kernels_attn.cuh
  - engine/src/qwen35/q36_kernels.cuh
  - engine/src/qwen35/q36ref.cu

Checks:
  1. Zero __builtin_nontemporal_load / __builtin_nontemporal_store (MALL-preserving loads).
  2. Every __shared__ array declaration carries explicit 16B alignment (alignas(16) / __align__(16)).
  3. Zero DPP bound_ctrl=false hazards (__builtin_amdgcn_update_dpp / __builtin_amdgcn_mov_dpp).
  4. Every __global__ kernel specifies __launch_bounds__(maxThreads, minBlocks).
  5. Env hygiene: zero static const ... std::getenv and zero raw atoi(getenv(...)).
  6. audit_shared_align.py --fail-on P2 and audit_rdna3_roofline.py --fail-on P2 --audit
     both pass with P0=0 P1=0 P2=0 across all 4 files.
"""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"
AUDIT_SHARED_ALIGN = TOOLS_DIR / "audit_shared_align.py"
AUDIT_ROOFLINE = TOOLS_DIR / "audit_rdna3_roofline.py"

TARGET_FILES: tuple[Path, ...] = (
    ROOT / "engine" / "src" / "qwen35" / "q36_engine_kernels_seq.cuh",
    ROOT / "engine" / "src" / "qwen35" / "q36_engine_kernels_attn.cuh",
    ROOT / "engine" / "src" / "qwen35" / "q36_kernels.cuh",
    ROOT / "engine" / "src" / "qwen35" / "q36ref.cu",
)

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")
_RE_NONTEMPORAL = re.compile(r"\b__builtin_nontemporal_(?:load|store)\b")
_RE_DPP_BOUND_CTRL_FALSE = re.compile(
    r"\b__builtin_amdgcn_(?:update|mov)_dpp\s*\((?:[^();]|\([^()]*\))*,\s*(?:false|0)\s*\)"
)
_RE_STATIC_GETENV = re.compile(r"\bstatic\s+(?:const\s+)?[^;\n]*\b(?:std::)?getenv\s*\(")
_RE_ATOI_GETENV = re.compile(r"\b(?:std::)?atoi\s*\(\s*(?:std::)?getenv\s*\(")
_RE_LAUNCH_BOUNDS_2ARG = re.compile(r"__launch_bounds__\s*\(\s*[^,)]+,\s*[^)]+\)")


def _strip_comments(text: str) -> str:
    text = _RE_BLOCK_COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    return _RE_LINE_COMMENT.sub("", text)


class TestRx7800xtQ36KernelsInvariants(unittest.TestCase):
    def test_target_files_exist(self) -> None:
        for path in TARGET_FILES:
            self.assertTrue(path.is_file(), f"Missing target file: {path}")

    def test_zero_nontemporal_loads(self) -> None:
        for path in TARGET_FILES:
            cleaned = _strip_comments(path.read_text(encoding="utf-8"))
            matches = _RE_NONTEMPORAL.findall(cleaned)
            self.assertEqual(
                matches,
                [],
                f"Found forbidden nontemporal builtins in {path.name}: {matches}",
            )

    def test_shared_memory_alignas16_hygiene(self) -> None:
        for path in TARGET_FILES:
            cleaned = _strip_comments(path.read_text(encoding="utf-8"))
            for lineno, line in enumerate(cleaned.splitlines(), 1):
                if "__shared__" not in line:
                    continue
                stripped = line.strip()
                if stripped.startswith("extern __shared__"):
                    has_align = ("__align__(16)" in stripped) or ("alignas(16)" in stripped)
                    self.assertTrue(
                        has_align,
                        f"{path.name}:{lineno} extern __shared__ missing 16B alignment: {stripped}",
                    )
                else:
                    self.assertIn(
                        "alignas(16)",
                        stripped,
                        f"{path.name}:{lineno} __shared__ missing alignas(16): {stripped}",
                    )
                    # Disallow comma-separated multi-declarator __shared__ lines
                    self.assertNotIn(
                        ",",
                        stripped.split("alignas(16)", 1)[1],
                        f"{path.name}:{lineno} multi-declarator __shared__ line: {stripped}",
                    )

    def test_zero_dpp_bound_ctrl_false(self) -> None:
        for path in TARGET_FILES:
            cleaned = _strip_comments(path.read_text(encoding="utf-8"))
            matches = _RE_DPP_BOUND_CTRL_FALSE.findall(cleaned)
            self.assertEqual(
                matches,
                [],
                f"Found DPP bound_ctrl=false in {path.name}: {matches}",
            )

    def test_all_global_kernels_have_two_arg_launch_bounds(self) -> None:
        for path in TARGET_FILES:
            cleaned = _strip_comments(path.read_text(encoding="utf-8"))
            for lineno, line in enumerate(cleaned.splitlines(), 1):
                if "__global__" not in line:
                    continue
                self.assertRegex(
                    line,
                    _RE_LAUNCH_BOUNDS_2ARG,
                    f"{path.name}:{lineno} __global__ missing __launch_bounds__(threads, minBlocks): {line.strip()}",
                )

    def test_env_hygiene(self) -> None:
        for path in TARGET_FILES:
            cleaned = _strip_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(
                _RE_STATIC_GETENV.search(cleaned),
                f"Found static ... getenv() caching in {path.name}",
            )
            self.assertIsNone(
                _RE_ATOI_GETENV.search(cleaned),
                f"Found raw atoi(getenv(...)) in {path.name}",
            )

    def test_audit_shared_align_zero_findings(self) -> None:
        cmd = [sys.executable, str(AUDIT_SHARED_ALIGN), "--fail-on", "P2", *(str(p) for p in TARGET_FILES)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(
            res.returncode,
            0,
            f"audit_shared_align.py failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}",
        )
        self.assertIn("P0=0 P1=0 P2=0", res.stdout)

    def test_audit_rdna3_roofline_zero_findings(self) -> None:
        cmd = [
            sys.executable,
            str(AUDIT_ROOFLINE),
            "--fail-on",
            "P2",
            "--audit",
            *(str(p) for p in TARGET_FILES),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(
            res.returncode,
            0,
            f"audit_rdna3_roofline.py failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}",
        )
        self.assertIn("P0=0 P1=0 P2=0", res.stdout)


if __name__ == "__main__":
    unittest.main()
