#!/usr/bin/env python3
"""Compact invariant tests for engine/src/core/layer_pr18_gdn_moe.inl and nv_defaults.cpp.

Checks:
  1. Zero `static ... getenv` and zero raw `atoi(...)` across both files.
  2. Zero hot-loop `std::getenv` in GDN/MoE execution paths (only cached atomic helper).
  3. Unified single-source buffer layout tables, zero-byte/underflow guards, and
     deduplicated weight/activation helpers in layer_pr18_gdn_moe.inl.
  4. `constexpr` architecture profile tables, pre-reserved vectors, unified
     `set_env_if_unset`, and opt-in guards in nv_defaults.cpp.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GDN_MOE_INL = ROOT / "engine" / "src" / "core" / "layer_pr18_gdn_moe.inl"
NV_DEFAULTS_CPP = ROOT / "engine" / "src" / "core" / "nv_defaults.cpp"

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")
_RE_STATIC_GETENV = re.compile(r"\bstatic\b[^;{}]*(?:\{[^}]*\})?[^;]*\bgetenv\s*\(", re.DOTALL)
_RE_RAW_ATOI = re.compile(r"\b(?:std::)?atoi\s*\(")


def _strip_comments(text: str) -> str:
    return _RE_LINE_COMMENT.sub("", _RE_BLOCK_COMMENT.sub("", text))


class TestRx7800xtGdnMoeDefaultsInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gdn_code = _strip_comments(GDN_MOE_INL.read_text(encoding="utf-8"))
        cls.nv_code = _strip_comments(NV_DEFAULTS_CPP.read_text(encoding="utf-8"))

    def test_zero_static_getenv_and_zero_raw_atoi(self) -> None:
        for name, code in (("layer_pr18_gdn_moe.inl", self.gdn_code), ("nv_defaults.cpp", self.nv_code)):
            self.assertIsNone(_RE_STATIC_GETENV.search(code), f"{name} must not have static ... getenv()")
            self.assertIsNone(_RE_RAW_ATOI.search(code), f"{name} must not have raw atoi()")

    def test_gdn_moe_no_hot_loop_getenv(self) -> None:
        # Only pr18_env_flag_cached may call std::getenv in layer_pr18_gdn_moe.inl.
        hits = list(re.finditer(r"\b(?:std::)?getenv\s*\(", self.gdn_code))
        self.assertEqual(len(hits), 1, f"Expected exactly 1 cached getenv site, found {len(hits)}")
        self.assertIn("pr18_env_flag_cached", self.gdn_code)
        self.assertIn("std::atomic<int>& cache", self.gdn_code)

    def test_gdn_moe_unified_buffers_and_guards(self) -> None:
        c = self.gdn_code
        for sym in (
            "align16(",
            "pos_u64(",
            "q8k_bytes(",
            "q8_0_bytes(",
            "sum_aligned16(",
            "slice_aligned16(",
            "fill_gdn_buffer_parts(",
            "fill_moe_buffer_parts(",
            "resolve_quantized_weight(",
            "quantize_pair_activations(",
            "pr18_maybe_ensure_mall_pin(",
        ):
            self.assertIn(sym, c, f"Missing unified helper {sym}")
        # Zero-byte and overflow guards
        self.assertIn("if (st_al + cs > 0) cudaMemsetAsync(", c)
        self.assertIn("if (st > 0) cudaMemsetAsync(", c)
        self.assertIn("if (cs > 0) cudaMemsetAsync(", c)
        self.assertIn("if (n == 0) return true;", c)
        self.assertIn("if (ulayer + 1u > (std::numeric_limits<std::size_t>::max)() / ne) return;", c)
        # Reusable scratch (no per-step heap allocations) & opt-in capture guards
        self.assertIn("thread_local Pr18LayerRouteScratch scratch;", c)
        self.assertIn("pr18_stream_capturing(stream)", c)

    def test_nv_defaults_constexpr_tables_and_hygiene(self) -> None:
        c = self.nv_code
        for tbl in (
            "constexpr EnvKV kSm86Defaults[]",
            "constexpr EnvKV kSm89Defaults[]",
            "constexpr EnvKV kSm120Defaults[]",
            "constexpr EnvKV kSm70Defaults[]",
            "constexpr EnvKV kSm60Defaults[]",
            "constexpr EnvKV kSm121Defaults[]",
            "constexpr ArchProfile kArchProfiles[]",
            "constexpr const ArchProfile* find_arch_profile(int cc)",
            "constexpr EnvKV kSpecAdaptDefaults[]",
        ):
            self.assertIn(tbl, c, f"Missing constexpr table/lookup: {tbl}")
        # Single unified env setter (no duplicated _putenv_s/setenv boilerplate)
        self.assertEqual(len(re.findall(r"\bset_env_if_unset\s*\(", c)), 4)
        self.assertEqual(len(re.findall(r"\bsetenv\s*\(", c)), 1)
        self.assertEqual(len(re.findall(r"\b_putenv_s\s*\(", c)), 1)
        # Vector pre-reservation & opt-in SM86 spec adapt gate
        self.assertGreaterEqual(len(re.findall(r"\.reserve\s*\(", c)), 4)
        self.assertIn('std::getenv("STRATA_SPEC_ADAPT_SM86")', c)
        self.assertIn("v == nullptr || v[0] != '1'", c)


if __name__ == "__main__":
    unittest.main()
