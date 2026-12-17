#!/usr/bin/env python3
"""Invariants for RX 7800 XT (gfx1101) Prefill MoE Fused IQ HIP & GDN Chunk/WMMA.

Verifies:
  - engine/src/prefill/moe_fused_iq_hip_h11p.cuh
  - engine/src/prefill/moe_fused.cu
  - engine/src/prefill/gdn_chunk.cu
  - engine/src/prefill/gdn_wmma12.inc

Checks:
  1. Zero __builtin_nontemporal_load / __builtin_nontemporal_store (MALL-preserving cached loads).
  2. 16-byte LDS alignment hygiene on all __shared__ declarations (alignas(16) / __align__(16)+).
  3. Zero DPP bound_ctrl=false (__builtin_amdgcn_update_dpp / __builtin_amdgcn_mov_dpp).
  4. Env-guard hygiene: zero static const ... getenv() and zero raw atoi(getenv()).
  5. Clean zero-token / empty-tile prefill skip guards.
  6. Both audit_shared_align.py and audit_rdna3_roofline.py --audit report P0=0 P1=0 P2=0.
"""
from __future__ import annotations

import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFILL_FILES: tuple[Path, ...] = (
    ROOT / "engine" / "src" / "prefill" / "moe_fused_iq_hip_h11p.cuh",
    ROOT / "engine" / "src" / "prefill" / "moe_fused.cu",
    ROOT / "engine" / "src" / "prefill" / "gdn_chunk.cu",
    ROOT / "engine" / "src" / "prefill" / "gdn_wmma12.inc",
)
AUDIT_SHARED_ALIGN = ROOT / "tools" / "audit_shared_align.py"
AUDIT_ROOFLINE = ROOT / "tools" / "audit_rdna3_roofline.py"

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")
_RE_ALIGN16 = re.compile(
    r"(?:(?:__align__|alignas)\s*\(\s*(?:16|32|64|128|256|512)\s*\)"
    r"|__attribute__\s*\(\(\s*aligned\s*\(\s*(?:16|32|64|128|256|512)\s*\)\s*\)\)"
    r"|\bSTRATA_SHARED_ALIGN16\b)"
)


def _strip_comments(text: str) -> str:
    return _RE_LINE_COMMENT.sub("", _RE_BLOCK_COMMENT.sub("", text))


class TestRx7800xtPrefillMoeGdnInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.sources: dict[str, str] = {}
        self.codes: dict[str, str] = {}
        for path in PREFILL_FILES:
            self.assertTrue(path.is_file(), f"Missing target file: {path}")
            src = path.read_text(encoding="utf-8")
            self.sources[path.name] = src
            self.codes[path.name] = _strip_comments(src)

    def test_zero_nontemporal_loads_and_cached_helpers_present(self) -> None:
        nt_re = re.compile(r"\b__builtin_nontemporal_(?:load|store)\b")
        for name, code in self.codes.items():
            self.assertIsNone(
                nt_re.search(code),
                f"{name} must not use __builtin_nontemporal_load/store on gfx1101",
            )

        h11p = self.codes["moe_fused_iq_hip_h11p.cuh"]
        self.assertIn("nh_cached_ld32", h11p)
        self.assertIn("nh_cached_ld64", h11p)
        self.assertNotIn("nh_nt_ld32", h11p)
        self.assertNotIn("nh_nt_ld64", h11p)

        moe = self.codes["moe_fused.cu"]
        self.assertIn("cached_load_uint4", moe)
        self.assertNotIn("nt_load_uint4", moe)

    def test_shared_memory_align16_hygiene(self) -> None:
        shared_stmt_re = re.compile(r"(?:extern\s+|static\s+)?__shared__\b[^;]+;")
        for name, code in self.codes.items():
            matches = list(shared_stmt_re.finditer(code))
            self.assertGreater(len(matches), 0, f"Expected __shared__ declarations in {name}")
            for m in matches:
                decl = " ".join(m.group(0).split())
                self.assertIsNotNone(
                    _RE_ALIGN16.search(decl),
                    f"Unaligned __shared__ declaration in {name}: {decl}",
                )

        # Spot-check the specific R51 Stream 8 fixes.
        self.assertIn("__shared__ alignas(16) float wave0_total;", self.codes["gdn_chunk.cu"])
        self.assertIn("extern __shared__ __align__(16) unsigned char smem[];", self.codes["gdn_chunk.cu"])
        wmma12 = self.codes["gdn_wmma12.inc"]
        self.assertIn("__shared__ alignas(16) float part[16][4];", wmma12)
        self.assertIn("__shared__ alignas(16) float inv[ConvNormOnce ? 16 : 1];", wmma12)
        self.assertIn("__shared__ alignas(16) float sa[GW_VPK][GW_CK * GW_CK];", wmma12)
        self.assertIn("__shared__ alignas(16) float sg[GW_CK];", wmma12)

    def test_zero_dpp_bound_ctrl_false(self) -> None:
        dpp_false_re = re.compile(
            r"\b__builtin_amdgcn_(?:update_dpp|mov_dpp)\s*\([^;]*,\s*(?:false|0)\s*\)",
            re.IGNORECASE,
        )
        for name, code in self.codes.items():
            self.assertIsNone(
                dpp_false_re.search(code),
                f"{name} contains DPP intrinsic with bound_ctrl=false",
            )
        moe = self.codes["moe_fused.cu"]
        self.assertIn("__builtin_amdgcn_update_dpp(x, x, 0x160 | O, 0xF, 0xF, true)", moe)
        self.assertIn("__builtin_amdgcn_update_dpp(v, v, 0x160 | O, 0xF, 0xF, true)", moe)

    def test_env_hygiene_no_static_const_getenv_or_raw_atoi(self) -> None:
        static_const_getenv_re = re.compile(
            r"\bstatic\s+const\b[^;{}]*(?:\{[^}]*\})?[^;]*\bgetenv\s*\(",
            re.DOTALL,
        )
        raw_atoi_re = re.compile(r"\b(?:std::)?atoi\s*\(")
        for name, code in self.codes.items():
            self.assertIsNone(
                static_const_getenv_re.search(code),
                f"{name} contains forbidden static const ... getenv()",
            )
            self.assertIsNone(
                raw_atoi_re.search(code),
                f"{name} contains forbidden raw atoi()",
            )
        self.assertIn("std::strtol", self.codes["gdn_chunk.cu"])

    def test_zero_token_and_empty_tile_skip_guards(self) -> None:
        h11p = self.codes["moe_fused_iq_hip_h11p.cuh"]
        self.assertIn("if (nwork <= (int) blockIdx.x) return;", h11p)
        self.assertIn("if (nrows <= 0) continue;", h11p)
        self.assertLess(
            h11p.index("if (ne <= 0 || ne > kMaxBatch) return;"),
            h11p.index("if constexpr (grid_bytes(WT) > 0)"),
            "native_h11p_kernel should exit on empty expert batch before LDS grid load",
        )

        moe = self.codes["moe_fused.cu"]
        self.assertIn("if (nwork <= (int) blockIdx.x) return;", moe)
        self.assertIn("if (nrows <= 0) continue;", moe)

        gdn_chunk = self.codes["gdn_chunk.cu"]
        self.assertIn("if ((int) blockIdx.x * CH >= ntok) return;", gdn_chunk)

        wmma12 = self.codes["gdn_wmma12.inc"]
        self.assertIn("if (t0 >= T) return;", wmma12)
        self.assertIn("if (T <= 0) return;", wmma12)

    def test_audit_shared_align_zero_findings(self) -> None:
        cmd = [sys.executable, str(AUDIT_SHARED_ALIGN), *(str(p) for p in PREFILL_FILES)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"audit_shared_align.py failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("P0=0 P1=0 P2=0", proc.stdout)

    def test_audit_rdna3_roofline_zero_findings(self) -> None:
        cmd = [sys.executable, str(AUDIT_ROOFLINE), "--audit", *(str(p) for p in PREFILL_FILES)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"audit_rdna3_roofline.py failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("P0=0 P1=0 P2=0", proc.stdout)


if __name__ == "__main__":
    unittest.main()
