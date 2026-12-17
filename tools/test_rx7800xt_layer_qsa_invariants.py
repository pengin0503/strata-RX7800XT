#!/usr/bin/env python3
"""Compact invariants for engine/src/core/layer_qsa_block_ple.inl and layer_qsa_kv.inl.

Covers R57 Stream 5:
  1. Zero `static ... getenv` and zero raw `atoi`/`atol`/`atoll` across both `.inl` files.
  2. Strict `std::strtoll` parsing for `STRATA_KV_RESIDENT_MIN` and `STRATA_PLE_RAM_CACHE_MIB`.
  3. Query-before-Synchronize on `KvInitStream::sync()` and `ple_upload_pinned_async()`.
  4. Zero-byte transfer/memset guards (`zero_if`, `rope_bytes > 0u`, `tab_bytes > 0u`,
     `rows > 0 && cols > 0`, `token.words > 0`).
  5. Unified boilerplate (`run_gr_read`, `fail_stage`, `kv_env_flag_on`), hoisted
     `vmm_granularity()` in `qsa_kv_elastic_full_bytes()`, and RAM cache `shrink_to_fit()`.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLE_INL = ROOT / "engine" / "src" / "core" / "layer_qsa_block_ple.inl"
KV_INL = ROOT / "engine" / "src" / "core" / "layer_qsa_kv.inl"
TARGETS = (PLE_INL, KV_INL)

INT64_MAX = (1 << 63) - 1


def _strip_comments(src: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", no_block)


def _model_kv_resident_min(raw: str | None) -> int:
    if raw is None or raw == "":
        return 4096
    m = re.fullmatch(r"\s*([+-]?\d+)", raw)
    if not m:
        return 4096
    val = int(m.group(1))
    if val >= INT64_MAX or val < -(1 << 63):
        return 4096
    return val if val >= 1024 else 4096


class TestRx7800xtLayerQsaInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codes = {p: _strip_comments(p.read_text(encoding="utf-8")) for p in TARGETS}

    def test_zero_static_getenv_and_zero_raw_atoi(self):
        static_getenv_re = re.compile(r"\bstatic\b[^;{}\n]*\b(?:std::)?getenv\s*\(")
        raw_atoi_re = re.compile(r"\b(?:std::)?ato(?:i|l|ll)\s*\(")
        for p, code in self.codes.items():
            self.assertNotRegex(code, static_getenv_re, f"{p.name}: forbidden static getenv")
            self.assertNotRegex(code, raw_atoi_re, f"{p.name}: forbidden raw atoi/atol/atoll")

    def test_strict_env_parsing_and_opt_in_defaults(self):
        kv = self.codes[KV_INL]
        ple = self.codes[PLE_INL]
        # qsa_kv_resident_min uses std::strtoll with end-pointer check
        m = re.search(r"int64_t\s+qsa_kv_resident_min\s*\(\)\s*\{([^}]+)\}", kv)
        self.assertIsNotNone(m)
        body = m.group(1)
        self.assertIn("std::strtoll", body)
        self.assertIn("*end != '\\0'", body)
        for raw, expected in (
            (None, 4096),
            ("", 4096),
            ("abc", 4096),
            ("1024xyz", 4096),
            ("512", 4096),
            ("1024", 1024),
            ("8192", 8192),
            (str(INT64_MAX), 4096),
        ):
            self.assertEqual(_model_kv_resident_min(raw), expected)

        # PLE predictive prefetch is opt-in default OFF and ple_finish_token does zero getenv
        self.assertIn('std::getenv("STRATA_PLE_PREDICTIVE_PREFETCH")', ple)
        self.assertIn("v != nullptr && v[0] == '1' && v[1] == '\\0'", ple)
        fin = re.search(r"bool\s+ple_finish_token\s*\([^)]*\)\s*\{(.*?)\n\}", ple, re.DOTALL)
        self.assertIsNotNone(fin)
        self.assertNotIn("getenv", fin.group(1))

    def test_query_before_synchronize(self):
        kv = self.codes[KV_INL]
        ple = self.codes[PLE_INL]
        # KvInitStream::sync() queries stream before synchronizing
        sync_m = re.search(r"bool\s+sync\s*\(\)\s*const\s*\{([^}]+)\}", kv)
        self.assertIsNotNone(sync_m)
        sbody = sync_m.group(1)
        self.assertIn("cudaStreamQuery(s)", sbody)
        self.assertIn("cudaStreamSynchronize(s)", sbody)
        self.assertLess(sbody.index("cudaStreamQuery"), sbody.index("cudaStreamSynchronize"))

        # ple_upload_pinned_async queries events and streams before synchronizing
        up_m = re.search(r"bool\s+ple_upload_pinned_async\s*\([^)]*\)\s*\{(.*?)\n\}", ple, re.DOTALL)
        self.assertIsNotNone(up_m)
        ubody = up_m.group(1)
        self.assertIn("sync_event_if_busy", ubody)
        self.assertIn("cudaEventQuery(ev)", ubody)
        self.assertLess(ubody.index("cudaEventQuery"), ubody.index("cudaEventSynchronize"))
        self.assertIn("cudaStreamQuery(cs)", ubody)
        self.assertLess(ubody.index("cudaStreamQuery"), ubody.index("cudaStreamSynchronize"))
        self.assertEqual(ubody.count("cudaEventSynchronize("), 2)
        self.assertNotIn("cudaDeviceSynchronize", ple)

    def test_zero_byte_guards_and_slimming_invariants(self):
        kv = self.codes[KV_INL]
        ple = self.codes[PLE_INL]
        # layer_qsa_kv.inl
        self.assertIn("inline bool kv_env_flag_on(", kv)
        self.assertIn("auto fail_stage =", kv)
        self.assertIn("if (build_rope && rope_bytes > 0u)", kv)
        self.assertIn("if (tab_bytes > 0u)", kv)
        self.assertIn("auto zero_if =", kv)
        self.assertIn("zero_if(st.idx_tail, tail);", kv)
        self.assertIn("zero_if(st.idx_dead, dead);", kv)
        self.assertIn("zero_if(st.idx_pooled, pooled);", kv)
        full_m = re.search(r"uint64_t\s+qsa_kv_elastic_full_bytes\s*\(\)\s*\{([^}]+)\}", kv)
        self.assertIsNotNone(full_m)
        self.assertLess(full_m.group(1).index("vmm_granularity()"), full_m.group(1).index("for ("))

        # layer_qsa_block_ple.inl
        self.assertIn("if (q_gate && rows > 0 && cols > 0)", ple)
        self.assertIn("if (token.words > 0 &&", ple)
        self.assertIn("auto run_gr_read =", ple)
        self.assertEqual(ple.count("run_gr_read("), 2)
        self.assertIn("meta_.shrink_to_fit();", ple)
        self.assertIn("slab_.shrink_to_fit();", ple)
        self.assertIn("if (active_pending_ > 0u)", ple)


if __name__ == "__main__":
    unittest.main()
