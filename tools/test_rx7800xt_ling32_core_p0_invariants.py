#!/usr/bin/env python3
"""Invariants and RDNA3 static audits for Ling32, Core & Q4Lite P0 sweep.

Covers pengin0503/strata-RX7800XT R51 Stream 10 across all 8 target GPU files:
  1. Zero `__builtin_nontemporal_load` / `__builtin_nontemporal_store` (MALL-preserving loads).
  2. 16-byte `__shared__` LDS alignment hygiene (including `remote_expert_opt.cu` `s_row`/`s_weight`
     and multi-declarator `__shared__` arrays).
  3. Zero unsafe DPP `bound_ctrl=false` / `__builtin_amdgcn_mov_dpp(..., false)`.
  4. Env hygiene: zero `static const ... std::getenv` and zero raw `atoi(getenv)` / `std::atoi`.
  5. RDNA3 (`gfx1101`) static audits: `audit_shared_align.py --fail-on P2` and
     `audit_rdna3_roofline.py --fail-on P2 --audit` (`P0=0 P1=0 P2=0`).
"""
from __future__ import annotations

import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TARGET_REL_PATHS: tuple[str, ...] = (
    "engine/src/ling32/ling32_layers_part1.cuh",
    "engine/src/ling32/ling32_layers_part2.cuh",
    "engine/src/ling32/ling32_layers.cu",
    "engine/src/ling32/ling32_vision_gpu.cu",
    "engine/src/ling32/ling32_kernels.cu",
    "engine/src/core/remote_expert_opt.cu",
    "engine/src/q4lite/q4_elastic.cu",
    "engine/src/q4lite/q4_gdn_wmma_g12.inc",
)

TARGET_FILES: tuple[Path, ...] = tuple(ROOT / rel for rel in TARGET_REL_PATHS)

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")
_RE_NONTEMPORAL = re.compile(r"\b__builtin_nontemporal_(?:load|store)\b")
_RE_ALIGN16 = re.compile(
    r"(?:"
    r"(?:__align__|alignas)\s*\(\s*(?:16|32|64|128|256|512|1024|2048|4096)\s*\)"
    r"|alignas\s*\(\s*(?:float4|int4|uint4|double2|long2|ulong2)\s*\)"
    r"|__attribute__\s*\(\(\s*aligned\s*\(\s*(?:16|32|64|128|256|512|1024|2048|4096)\s*\)\s*\)\)"
    r"|\bSTRATA_SHARED_ALIGN16\b"
    r")"
)
_RE_SHARED_ARRAY_LINE = re.compile(r"\b__shared__\b[^;\n]*\[")
_RE_STATIC_CONST_GETENV = re.compile(r"\bstatic\s+const\b[^\n;]*\bgetenv\s*\(")
_RE_RAW_ATOI = re.compile(r"\b(?:std::)?atoi\s*\(")
_RE_DPP_BOUND_CTRL_FALSE = re.compile(r"\bbound_ctrl\s*[:=]\s*(?:false|0)\b", re.IGNORECASE)
_RE_MOV_DPP_BOUND_CTRL_FALSE = re.compile(
    r"\b__builtin_amdgcn_mov_dpp\s*\((?:[^();]|\([^()]*\))*,\s*(?:false|0)\s*\)",
    re.IGNORECASE,
)


def _strip_comments(src: str) -> str:
    no_block = _RE_BLOCK_COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), src)
    return _RE_LINE_COMMENT.sub("", no_block)


class TestLing32CoreQ4LiteP0Invariants(unittest.TestCase):
    def test_all_target_files_exist(self) -> None:
        for path in TARGET_FILES:
            self.assertTrue(path.is_file(), f"Missing target file: {path}")

    def test_zero_nontemporal_loads_or_stores(self) -> None:
        for path in TARGET_FILES:
            cleaned = _strip_comments(path.read_text(encoding="utf-8"))
            hits = _RE_NONTEMPORAL.findall(cleaned)
            self.assertEqual(hits, [], f"Forbidden nontemporal intrinsic in {path}: {hits}")

        q4_elastic = _strip_comments((ROOT / "engine/src/q4lite/q4_elastic.cu").read_text(encoding="utf-8"))
        m = re.search(r"count_route_kernel\s*\([^)]*\)\s*\{.*?\n\}", q4_elastic, re.DOTALL)
        self.assertIsNotNone(m, "count_route_kernel not found in q4_elastic.cu")
        self.assertIn("const int e = ridx[i];", m.group(0))

    def test_shared_array_align16_hygiene(self) -> None:
        for path in TARGET_FILES:
            cleaned = _strip_comments(path.read_text(encoding="utf-8"))
            for lineno, line in enumerate(cleaned.splitlines(), 1):
                if _RE_SHARED_ARRAY_LINE.search(line):
                    self.assertIsNotNone(
                        _RE_ALIGN16.search(line),
                        f"Unaligned __shared__ array at {path}:{lineno}: {line.strip()}",
                    )

        remote_opt = (ROOT / "engine/src/core/remote_expert_opt.cu").read_text(encoding="utf-8")
        self.assertIn("__shared__ alignas(16) int32_t s_row[K];", remote_opt)
        self.assertIn("__shared__ alignas(16) float s_weight[K];", remote_opt)

    def test_dpp_bound_ctrl_hygiene(self) -> None:
        for path in TARGET_FILES:
            cleaned = _strip_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(
                _RE_DPP_BOUND_CTRL_FALSE.search(cleaned),
                f"Unsafe DPP bound_ctrl=false in {path}",
            )
            self.assertIsNone(
                _RE_MOV_DPP_BOUND_CTRL_FALSE.search(cleaned),
                f"Unsafe __builtin_amdgcn_mov_dpp(..., false) in {path}",
            )

    def test_env_hygiene_no_static_const_getenv_or_raw_atoi(self) -> None:
        for path in TARGET_FILES:
            cleaned = _strip_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(
                _RE_STATIC_CONST_GETENV.search(cleaned),
                f"Forbidden static const getenv caching in {path}",
            )
            self.assertIsNone(
                _RE_RAW_ATOI.search(cleaned),
                f"Forbidden raw atoi() in {path}; use strict strtol parsing",
            )

    def test_audit_shared_align_zero_findings(self) -> None:
        cmd = [
            sys.executable,
            str(ROOT / "tools" / "audit_shared_align.py"),
            "--fail-on",
            "P2",
            *(str(p) for p in TARGET_FILES),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"audit_shared_align failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("P0=0 P1=0 P2=0", res.stdout)

    def test_audit_rdna3_roofline_zero_findings(self) -> None:
        cmd = [
            sys.executable,
            str(ROOT / "tools" / "audit_rdna3_roofline.py"),
            "--fail-on",
            "P2",
            "--audit",
            *(str(p) for p in TARGET_FILES),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"audit_rdna3_roofline failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("P0=0 P1=0 P2=0", res.stdout)


if __name__ == "__main__":
    unittest.main()
