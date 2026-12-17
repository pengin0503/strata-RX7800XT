#!/usr/bin/env python3
"""Compact invariants for DFlash2 engine core optimization & slimming.

Covers R57 Stream 6:
  - engine/src/core/dflash2.cpp
  - engine/src/core/dflash2_runtime.inl
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DFLASH2_CPP = ROOT / "engine" / "src" / "core" / "dflash2.cpp"
DFLASH2_RT = ROOT / "engine" / "src" / "core" / "dflash2_runtime.inl"
TARGETS = (DFLASH2_CPP, DFLASH2_RT)


def _strip_comments(src: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", no_block)


class TestRx7800xtDflash2Invariants(unittest.TestCase):
    def setUp(self):
        self.codes = {p: _strip_comments(p.read_text(encoding="utf-8")) for p in TARGETS}

    def test_zero_static_getenv_and_raw_atoi_getenv(self):
        static_env = re.compile(r"\bstatic\b[^;{}]*\b(?:std::)?getenv\s*\(", re.DOTALL)
        atoi_env = re.compile(r"\b(?:std::)?atoi\s*\(\s*(?:std::)?getenv\s*\(")
        for p, code in self.codes.items():
            self.assertNotRegex(code, static_env, f"{p.name}: forbidden static ... getenv")
            self.assertNotRegex(code, atoi_env, f"{p.name}: forbidden raw atoi(getenv(...))")

    def test_query_before_synchronize_and_zero_device_sync(self):
        cpp = self.codes[DFLASH2_CPP]
        rt = self.codes[DFLASH2_RT]
        combined = cpp + "\n" + rt

        self.assertNotRegex(combined, re.compile(r"\b(?:cuda|hip)DeviceSynchronize\s*\("))
        self.assertIn("cudaStreamQuery(s)", cpp)
        self.assertIn("cudaEventQuery(ev)", cpp)
        self.assertEqual(len(re.findall(r"\bcudaStreamSynchronize\s*\(", combined)), 1)
        self.assertEqual(len(re.findall(r"\bcudaEventSynchronize\s*\(", combined)), 1)
        self.assertIn("df2_stream_sync(cs_)", rt)
        self.assertIn("df2_event_sync(cb->ev[s])", rt)

    def test_zero_byte_copy_and_memset_guards(self):
        cpp = self.codes[DFLASH2_CPP]
        rt = self.codes[DFLASH2_RT]
        combined = cpp + "\n" + rt

        for helper in ("df2_memcpy_nz", "df2_memcpy_async_nz", "df2_memset_nz"):
            self.assertIn(helper, cpp)
        self.assertEqual(len(re.findall(r"\bcudaMemcpy\s*\(", combined)), 1)
        self.assertEqual(len(re.findall(r"\bcudaMemcpyAsync\s*\(", combined)), 1)
        self.assertEqual(len(re.findall(r"\bcudaMemset\s*\(", combined)), 1)
        self.assertIn("if (bytes == 0) return false;", cpp)
        self.assertIn("if (rows <= 0 || row == 0) return true;", rt)
        self.assertIn("s.first > 0", rt)
        self.assertIn("if (log_on_ && n > 0)", rt)

    def test_deduplicated_env_and_slimming_helpers(self):
        cpp = self.codes[DFLASH2_CPP]
        rt = self.codes[DFLASH2_RT]

        for sym in (
            "df2_env_bit(",
            "df2_publish_meta(",
            "df2_gather_head_rows(",
            "dispatch_gemm(",
            "ensure_ptrs(",
            "is_swift_q4_lite(",
        ):
            self.assertIn(sym, cpp, f"dflash2.cpp missing unified helper {sym}")

        # record_block() reads STRATA_DF2_DUMP at most once (not 3x).
        m = re.search(r"bool\s+Dflash2Drafter::record_block\b.*?\n\}", rt, flags=re.DOTALL)
        self.assertIsNotNone(m)
        self.assertEqual(m.group(0).count("STRATA_DF2_DUMP"), 1)

        # Pack index line buffer hoisted out of loop in load().
        self.assertRegex(cpp, r"std::string\s+line;\s*for\s*\(")
        self.assertIn("line.assign(index, i, j - i);", cpp)

        # Preserve Wave 25 dynamic conv strides & runtime include.
        self.assertIn('#include "dflash2_runtime.inl"', cpp)
        self.assertIn("const int dyn_cols = 4 * (N_ / group_);", rt)
        self.assertIn("const int dyn_half = dyn_cols / 2;", rt)


if __name__ == "__main__":
    unittest.main()
