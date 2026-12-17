#!/usr/bin/env python3
"""Invariants and RDNA3 static audits for Elastic KV VRAM reduction & active-range copy/zeroing.

Covers pengin0503/strata-RX7800XT R50 Stream 1 (`engine/src/q4lite/q4_kv_elastic.{hpp,cu}`):
  1. Active-range byte clamping math & property invariants (no overflow, never touches unused tail).
  2. Active-range-only `cudaMemsetAsync` / `cudaMemcpyAsync` invariants (zero full-buffer tail copies/zeros).
  3. Opt-in `STRATA_KV_ELASTIC_TRIM` (default OFF) & `kv_elastic_trim_to_fit(...)` / `trim_to_fit(...)` invariants.
  4. Dynamic `std::getenv` hygiene (no `static const` env caching, no raw `atoi(getenv(...))`).
  5. RDNA3 (`gfx1101`) static audits: `audit_shared_align.py` and `audit_rdna3_roofline.py --audit` (`P0=0 P1=0 P2=0`).
"""
from __future__ import annotations

import random
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
Q4LITE_DIR = ROOT / "engine" / "src" / "q4lite"
KV_HPP = Q4LITE_DIR / "q4_kv_elastic.hpp"
KV_CU = Q4LITE_DIR / "q4_kv_elastic.cu"


def model_kv_elastic_active_bytes(
    active_cells: int, per_cell: int, mapped_bytes: int, full_bytes: int
) -> int:
    """Exact Python mirror of strata::q4lite::kv_elastic_active_bytes()."""
    if active_cells <= 0 or per_cell == 0 or mapped_bytes == 0 or full_bytes == 0:
        return 0
    cap = min(mapped_bytes, full_bytes)
    if active_cells > cap // per_cell:
        return cap
    return min(active_cells * per_cell, cap)


class TestKvElasticActiveRangeMath(unittest.TestCase):
    def test_edge_cases_and_overflow_clamping(self):
        gran = 2 * 1024 * 1024
        mapped = 4 * gran
        full = 64 * gran
        self.assertEqual(model_kv_elastic_active_bytes(0, 1024, mapped, full), 0)
        self.assertEqual(model_kv_elastic_active_bytes(-128, 1024, mapped, full), 0)
        self.assertEqual(model_kv_elastic_active_bytes(1024, 0, mapped, full), 0)
        self.assertEqual(model_kv_elastic_active_bytes(1024, 1024, 0, full), 0)
        self.assertEqual(model_kv_elastic_active_bytes(1024, 1024, mapped, 0), 0)
        # Exact active prefix
        self.assertEqual(model_kv_elastic_active_bytes(512, 1024, mapped, full), 512 * 1024)
        # Clamped to mapped when active_cells exceeds mapped
        self.assertEqual(model_kv_elastic_active_bytes((1 << 63) - 1, 1024, mapped, full), mapped)
        # Clamped to full when mapped > full (due to 2 MiB chunk rounding)
        self.assertEqual(model_kv_elastic_active_bytes(100_000, 1024, 16 * gran, 3 * gran + 4096), 3 * gran + 4096)

    def test_property_5000_random_tuples_never_exceed_mapped_or_full(self):
        rng = random.Random(20261217)
        for _ in range(5_000):
            per_cell = rng.choice([0, 16, 64, 256, 1024, 2048])
            mapped = rng.randint(0, 16 * (1 << 30))
            full = rng.randint(0, 16 * (1 << 30))
            c1 = rng.randint(-64, 2_000_000)
            c2 = c1 + rng.randint(0, 100_000)
            b1 = model_kv_elastic_active_bytes(c1, per_cell, mapped, full)
            b2 = model_kv_elastic_active_bytes(c2, per_cell, mapped, full)
            cap = min(mapped, full)
            self.assertGreaterEqual(b1, 0)
            self.assertLessEqual(b1, cap)
            self.assertLessEqual(b1, b2, "active bytes must be monotonic in active_cells")
            if c1 > 0 and per_cell > 0:
                self.assertEqual(b1, min(c1 * per_cell, cap))


class TestKvElasticSourceInvariants(unittest.TestCase):
    def setUp(self):
        self.hpp = KV_HPP.read_text(encoding="utf-8")
        self.cu = KV_CU.read_text(encoding="utf-8")

    def test_active_range_only_memset_and_memcpy_invariants(self):
        # Active-range clamping helper exists in header
        self.assertIn("kv_elastic_active_bytes(", self.hpp)
        self.assertIn("zero_active_range(", self.hpp)
        self.assertIn("copy_active_from(", self.hpp)
        self.assertIn("active_bytes(", self.hpp)
        self.assertIn("tail_bytes(", self.hpp)

        # ensure() must never memset or memcpy full/tail buffers
        m_ensure = re.search(
            r"bool KvElastic::ensure\(.*?\n\}", self.cu, re.DOTALL
        )
        self.assertIsNotNone(m_ensure, "KvElastic::ensure definition not found")
        ensure_body = m_ensure.group(0)
        self.assertNotIn("cudaMemset", ensure_body)
        self.assertNotIn("cudaMemcpy", ensure_body)

        # zero_active_range must compute bytes via kv_elastic_active_bytes and never pass q->full directly
        m_zero = re.search(
            r"uint64_t KvElastic::zero_active_range\(.*?\n\}", self.cu, re.DOTALL
        )
        self.assertIsNotNone(m_zero, "KvElastic::zero_active_range definition not found")
        zero_body = m_zero.group(0)
        self.assertIn("kv_elastic_active_bytes(", zero_body)
        self.assertIn("cudaMemsetAsync(q->range.base(), 0, static_cast<size_t>(bytes), stream)", zero_body)
        self.assertNotIn("q->full, stream", zero_body)

        # copy_active_from must compute bytes via kv_elastic_active_bytes and clamp to src.cells_mapped()
        m_copy = re.search(
            r"bool KvElastic::copy_active_from\(.*?\n\}", self.cu, re.DOTALL
        )
        self.assertIsNotNone(m_copy, "KvElastic::copy_active_from definition not found")
        copy_body = m_copy.group(0)
        self.assertIn("src.cells_mapped()", copy_body)
        self.assertIn("kv_elastic_active_bytes(", copy_body)
        self.assertIn("cudaMemcpyAsync(", copy_body)
        self.assertIn("cudaMemcpyDeviceToDevice", copy_body)

    def test_vram_trim_optin_default_off_and_reclaim_invariants(self):
        # Opt-in STRATA_KV_ELASTIC_TRIM helper is default OFF (strict == "1")
        self.assertIn('std::getenv("STRATA_KV_ELASTIC_TRIM")', self.hpp)
        self.assertIn("v != nullptr && v[0] == '1' && v[1] == '\\0'", self.hpp)
        self.assertIn("kv_elastic_trim_to_fit(", self.hpp)
        self.assertIn("trim_to_fit(", self.hpp)

        # trim_to_fit is opt-in (gated by kv_elastic_trim_enabled unless force == true)
        m_trim = re.search(
            r"uint64_t KvElastic::trim_to_fit\(.*?\n\}", self.cu, re.DOTALL
        )
        self.assertIsNotNone(m_trim, "KvElastic::trim_to_fit definition not found")
        trim_body = m_trim.group(0)
        self.assertIn("if (!force && !kv_elastic_trim_enabled()) return 0;", trim_body)
        self.assertIn("reclaim_above(", trim_body)

        # Free helper delegates cleanly to KvElastic::trim_to_fit
        self.assertIn("uint64_t kv_elastic_trim_to_fit(KvElastic& kv, int64_t active_cells, bool force)", self.cu)
        self.assertIn("return kv.trim_to_fit(active_cells, force);", self.cu)

        # HIP shrink_to_initial preserves STRATA_Q4_ELASTIC_KEEP default while allowing STRATA_KV_ELASTIC_TRIM=1
        self.assertIn('env_default_on("STRATA_Q4_ELASTIC_KEEP") && !kv_elastic_trim_enabled()', self.cu)

        # reclaim_above checks `if (!any) return 0;` before cudaDeviceSynchronize() and reuses h_scratch
        m_reclaim = re.search(
            r"uint64_t reclaim_above\(.*?\n    \}", self.cu, re.DOTALL
        )
        self.assertIsNotNone(m_reclaim, "Impl::reclaim_above definition not found")
        reclaim_body = m_reclaim.group(0)
        self.assertLess(
            reclaim_body.index("if (!any) return 0;"),
            reclaim_body.index("cudaDeviceSynchronize();"),
            "reclaim_above must skip cudaDeviceSynchronize when no excess chunks exist",
        )
        self.assertIn("auto& back = h_scratch;", reclaim_body)

    def test_dynamic_env_hygiene_no_static_const_or_raw_atoi_getenv(self):
        for path, text in ((KV_HPP, self.hpp), (KV_CU, self.cu)):
            # Strip line comments before checking code hygiene
            code = "\n".join(line.split("//", 1)[0] for line in text.splitlines())
            self.assertNotRegex(
                code,
                r"\bstatic\s+(?:const\s+)?(?:bool|int|auto|const\s+char\*)\b[^\n;]*getenv\s*\(",
                f"{path.name}: must not cache getenv() in static / static const",
            )
            self.assertNotRegex(
                code,
                r"\b(?:std::)?atoi\s*\(\s*(?:std::)?getenv\s*\(",
                f"{path.name}: must never use raw atoi(getenv(...))",
            )


class TestKvElasticRdna3StaticAudits(unittest.TestCase):
    def test_audit_shared_align_zero_findings(self):
        res = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "audit_shared_align.py"), str(KV_CU)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"audit_shared_align failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("P0=0 P1=0 P2=0", res.stdout)

    def test_audit_rdna3_roofline_zero_findings(self):
        res = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "audit_rdna3_roofline.py"), "--audit", str(KV_CU)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"audit_rdna3_roofline failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("P0=0 P1=0 P2=0", res.stdout)


if __name__ == "__main__":
    unittest.main()
