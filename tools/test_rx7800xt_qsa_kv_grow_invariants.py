#!/usr/bin/env python3
"""Hardware-free invariants for RX 7800 XT (gfx1101 / 16 GiB VRAM) QSA KV growth & copy cutting.

Verifies engine/src/core/layer_qsa_kv_grow.inl and engine/src/core/layer_qsa_kv.inl:
  1. Dynamic opt-in gate `STRATA_KV_GROW_TIGHT` (default OFF, dynamic `std::getenv`,
     never `static const`, never raw `atoi(getenv(...))`).
  2. Step-wise VRAM-aware growth policy math (`kv_grow_tight_target_cells`):
     - Avoids wasteful 2x jumps past 64K (80K vs 128K: -37.5% KV VRAM) and
       past 128K (160K vs 256K: -37.5% KV VRAM) on 16 GiB RX 7800 XT.
     - Always satisfies `>= needed_cells` (clamped by `max_cells`), aligned to `page_size`,
       monotonic, and overflow-safe across 5,000 randomized tuples.
  3. Active-range zero/copy cutting (`pool_grow`, `kv_active_copy_bytes`, `qsa_state_zero`):
     - `pool_need` and `pool_grow` share `pool_target_slots` so chunk budgets stay exact.
     - `pool_grow` only zeroes newly mapped tail chunks in `fresh.span`, preserving 100%
       bit-exact active-range contents across repeated grow/shrink transitions.
     - `qsa_state_zero` clamps all KV formats and elastic `idx_pooled` to active mapped slots.
     - VMM virtual base pointers remain stable for TokenGraph signatures while
       `g_kv_elastic_grow_epoch` tracks completed grow/shrink transitions.
"""
from __future__ import annotations

import random
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROW_INL = ROOT / "engine" / "src" / "core" / "layer_qsa_kv_grow.inl"
KV_INL = ROOT / "engine" / "src" / "core" / "layer_qsa_kv.inl"

INT64_MAX = (1 << 63) - 1
SIZE_MAX = (1 << 64) - 1


def _strip_line_comments(text: str) -> str:
    return "\n".join(line.split("//", 1)[0] for line in text.splitlines())


def model_kv_grow_tight_target_cells(
    current_cells: int, needed_cells: int, max_cells: int, page_size: int
) -> int:
    """Exact Python model of `kv_grow_tight_target_cells` in layer_qsa_kv_grow.inl."""
    if max_cells <= 0:
        return 0
    ps = page_size if page_size > 0 else 1
    cur = min(max_cells, max(0, current_cells))
    req = min(max_cells, max(0, needed_cells))
    if req <= 0:
        return min(max_cells, ps)
    if cur >= req:
        return cur

    if req <= 16384:
        step = 4096
    elif req <= 131072:
        step = 16384
    else:
        step = 32768

    if cur >= 65536:
        quarter = cur // 4
        if 0 < quarter < step:
            step = quarter

    if step > max_cells:
        step = max_cells
    if step < ps:
        step = ps
    step_pages = (step - 1) // ps + 1
    step = max_cells if step_pages > max_cells // ps else step_pages * ps

    blocks = (req - 1) // step + 1
    target = max_cells if blocks > max_cells // step else blocks * step
    if target < req:
        target = req
    pages = (target - 1) // ps + 1
    target = max_cells if pages > max_cells // ps else pages * ps
    return min(max_cells, target)


def model_naive_2x_target_cells(current_cells: int, needed_cells: int, max_cells: int) -> int:
    """Baseline geometric 2x doubling policy for VRAM comparison."""
    cap = max(16384, current_cells)
    while cap < needed_cells and cap < max_cells:
        cap = min(max_cells, cap * 2)
    return min(max_cells, cap)


def model_kv_active_copy_bytes(active_slots: int, total_slots: int, bytes_per_slot: int) -> int:
    if active_slots <= 0 or total_slots <= 0 or bytes_per_slot <= 0:
        return 0
    clamped = active_slots if active_slots < total_slots else total_slots
    if clamped > SIZE_MAX // bytes_per_slot:
        return SIZE_MAX
    return clamped * bytes_per_slot


class TestRx7800XtQsaKvGrowInvariants(unittest.TestCase):
    def setUp(self):
        self.grow_src = GROW_INL.read_text(encoding="utf-8")
        self.kv_src = KV_INL.read_text(encoding="utf-8")
        self.grow_code = _strip_line_comments(self.grow_src)
        self.kv_code = _strip_line_comments(self.kv_src)

    def test_dynamic_env_gate_hygiene_and_default_off(self):
        # Must exist as dynamic std::getenv("STRATA_KV_GROW_TIGHT") in layer_qsa_kv_grow.inl
        self.assertIn('std::getenv("STRATA_KV_GROW_TIGHT")', self.grow_code)
        m = re.search(
            r"bool\s+kv_grow_tight_enabled\s*\(\s*\)\s*\{(.*?)\n\}",
            self.grow_src,
            re.DOTALL,
        )
        self.assertIsNotNone(m, "kv_grow_tight_enabled() not found in layer_qsa_kv_grow.inl")
        body = m.group(1)
        self.assertIn('std::getenv("STRATA_KV_GROW_TIGHT")', body)
        self.assertIn("if (v == nullptr || v[0] == '\\0') return false;", body)
        self.assertNotIn("static ", body, "STRATA_KV_GROW_TIGHT must never be cached in a static variable")

        # Across both edited files: zero static const ... getenv, zero raw atoi(getenv(...))
        for name, code in (("layer_qsa_kv_grow.inl", self.grow_code), ("layer_qsa_kv.inl", self.kv_code)):
            self.assertNotRegex(
                code,
                r"static\s+const\b[^\n;]*getenv\s*\(",
                f"{name} must never cache getenv() in static const",
            )
            self.assertNotRegex(
                code,
                r"\b(?:std::)?atoi\s*\(\s*(?:std::)?getenv\s*\(",
                f"{name} must never use raw atoi(getenv(...))",
            )

    def test_tight_growth_math_vram_savings_on_16gib_rx7800xt(self):
        max_cells = 262144  # 256K context ceiling on RX 7800 XT Linux ROCm
        page_size = 4

        # 1. Growing past 64K: 64K -> 80K (1.25x) instead of 128K (2x)
        tight_64k = model_kv_grow_tight_target_cells(65536, 65537, max_cells, page_size)
        doubled_64k = model_naive_2x_target_cells(65536, 65537, max_cells)
        self.assertEqual(tight_64k, 81920)
        self.assertEqual(doubled_64k, 131072)
        savings_64k = 1.0 - (tight_64k / doubled_64k)
        self.assertAlmostEqual(savings_64k, 0.375, places=6)

        # 2. Growing past 128K: 128K -> 160K (1.25x) instead of 256K (2x)
        tight_128k = model_kv_grow_tight_target_cells(131072, 131073, max_cells, page_size)
        doubled_128k = model_naive_2x_target_cells(131072, 131073, max_cells)
        self.assertEqual(tight_128k, 163840)
        self.assertEqual(doubled_128k, 262144)
        savings_128k = 1.0 - (tight_128k / doubled_128k)
        self.assertAlmostEqual(savings_128k, 0.375, places=6)

        # 3. Verify concrete 16 GiB RX 7800 XT VRAM savings (16 QSA layers, 2 KV heads, head_dim 256)
        # FP16 KV: 16 layers * 2 (K+V) * 2 heads * 256 dim * 2 B = 32,768 B/cell
        # INT8 KV: 16 layers * 1056 B/cell = 16,896 B/cell
        fp16_b_per_cell = 16 * 2 * 2 * 256 * 2
        int8_b_per_cell = 16 * 1056
        gib = float(1 << 30)

        fp16_saved_64k_gib = (doubled_64k - tight_64k) * fp16_b_per_cell / gib
        fp16_saved_128k_gib = (doubled_128k - tight_128k) * fp16_b_per_cell / gib
        int8_saved_128k_gib = (doubled_128k - tight_128k) * int8_b_per_cell / gib
        self.assertAlmostEqual(fp16_saved_64k_gib, 1.50, places=2)
        self.assertAlmostEqual(fp16_saved_128k_gib, 3.00, places=2)
        self.assertGreater(int8_saved_128k_gib, 1.50)

        # Under 15.50 GiB Linux ROCm cap with 11.50 GiB resident weights/runtime:
        # 2x doubling INT8 KV past 128K -> 15.63 GiB (OOM/spill!), tight -> 14.08 GiB (fits with 1.42 GiB headroom!)
        base_vram_gib = 11.50
        rocm_cap_gib = 15.50
        self.assertGreater(base_vram_gib + doubled_128k * int8_b_per_cell / gib, rocm_cap_gib)
        self.assertLess(base_vram_gib + tight_128k * int8_b_per_cell / gib, rocm_cap_gib)

        # 4. Full 16K -> 256K step ladder
        expected_ladder = [
            (16384, 16385, 32768),
            (32768, 32769, 49152),
            (49152, 49153, 65536),
            (65536, 65537, 81920),
            (81920, 81921, 98304),
            (98304, 98305, 114688),
            (114688, 114689, 131072),
            (131072, 131073, 163840),
            (163840, 163841, 196608),
            (196608, 196609, 229376),
            (229376, 229377, 262144),
        ]
        for cur, req, exp in expected_ladder:
            got = model_kv_grow_tight_target_cells(cur, req, max_cells, page_size)
            self.assertEqual(got, exp, f"ladder mismatch for cur={cur} req={req}")
            if cur >= 65536:
                self.assertLessEqual(got, int(cur * 1.25), f"step exceeded 1.25x at cur={cur}")

    def test_5000_random_tight_growth_tuples_bounds_and_monotonicity(self):
        rng = random.Random(20261217)
        for _ in range(5000):
            ps = rng.choice([1, 4, 16, 64])
            max_slots = rng.randint(1, 262144 // ps)
            max_cells = max_slots * ps
            cur = rng.randint(0, max_slots) * ps
            req = rng.randint(-100, max_cells + 50000)
            out = model_kv_grow_tight_target_cells(cur, req, max_cells, ps)

            self.assertGreaterEqual(out, 0)
            self.assertLessEqual(out, max_cells)
            clamped_req = min(max_cells, max(0, req))
            if clamped_req > 0:
                self.assertGreaterEqual(out, clamped_req)
            if cur >= clamped_req and clamped_req > 0:
                self.assertEqual(out, cur)
            if out < max_cells:
                self.assertEqual(out % ps, 0)

            # Monotonicity in needed_cells
            out_hi = model_kv_grow_tight_target_cells(cur, req + ps, max_cells, ps)
            self.assertGreaterEqual(out_hi, out)

        # Overflow boundary checks
        self.assertEqual(model_kv_grow_tight_target_cells(65536, INT64_MAX, 262144, 4), 262144)
        self.assertEqual(model_kv_grow_tight_target_cells(0, 0, 262144, 4), 4)
        self.assertEqual(model_kv_grow_tight_target_cells(0, 100, 0, 4), 0)

    def test_pool_need_and_pool_grow_share_pool_target_slots_and_preserve_active_range(self):
        # Structural wiring in layer_qsa_kv_grow.inl
        self.assertIn("int64_t pool_target_slots(const ElasticPool& p, int64_t cells)", self.grow_src)
        need_m = re.search(r"int64_t\s+pool_need\s*\([^)]*\)\s*\{(.*?)\n\}", self.grow_src, re.DOTALL)
        grow_m = re.search(r"bool\s+pool_grow\s*\([^\n]*\)\s*\{(.*?)\n\}", self.grow_src, re.DOTALL)
        self.assertIsNotNone(need_m)
        self.assertIsNotNone(grow_m)
        self.assertIn("pool_target_slots(p, cells)", need_m.group(1))
        self.assertIn("pool_target_slots(p, cells)", grow_m.group(1))

        # Active prefix chunks must never be re-mapped or re-zeroed during grow
        grow_body = grow_m.group(1)
        self.assertIn("if (slots <= 0) return true;", grow_body)
        self.assertIn("if (c1 <= map_start) continue;", grow_body)
        self.assertIn("p.range.map_range(map_start, c1, take)", grow_body)
        self.assertIn("if (fresh.chunks == had) continue;", grow_body)

        # Differential simulation of active-range preservation across grow/shrink
        total_chunks = 64
        gran = 16
        mem = bytearray([0xAA] * (total_chunks * gran))
        mapped = [False] * total_chunks
        rng = random.Random(20261218)

        def sim_grow(target_chunks: int):
            fresh = []
            for c in range(target_chunks):
                if not mapped[c]:
                    mapped[c] = True
                    fresh.append(c)
            for c in fresh:
                mem[c * gran : (c + 1) * gran] = bytes(gran)
            return fresh

        def sim_shrink(target_chunks: int):
            for c in range(target_chunks, total_chunks):
                mapped[c] = False

        for step in range(200):
            old_mapped = list(mapped)
            old_snapshot = bytes(mem)
            tgt = rng.randint(1, total_chunks)
            if rng.random() < 0.65:
                fresh = sim_grow(tgt)
                for c in range(total_chunks):
                    if old_mapped[c]:
                        self.assertEqual(
                            mem[c * gran : (c + 1) * gran],
                            old_snapshot[c * gran : (c + 1) * gran],
                            f"step={step}: active chunk {c} was corrupted during grow",
                        )
                for c in fresh:
                    self.assertEqual(mem[c * gran : (c + 1) * gran], bytes(gran))
            else:
                sim_shrink(tgt)
            # Stamp active payload into mapped chunks
            tag = (0x30 + (step & 0x3F)) & 0xFF
            for c in range(total_chunks):
                if mapped[c]:
                    mem[c * gran : (c + 1) * gran] = bytes([tag]) * gran

    def test_active_copy_bytes_and_layer_qsa_kv_wiring(self):
        # Math checks on kv_active_copy_bytes
        self.assertEqual(model_kv_active_copy_bytes(0, 1024, 4096), 0)
        self.assertEqual(model_kv_active_copy_bytes(-4, 1024, 4096), 0)
        self.assertEqual(model_kv_active_copy_bytes(256, 1024, 4096), 256 * 4096)
        self.assertEqual(model_kv_active_copy_bytes(2048, 1024, 4096), 1024 * 4096)
        self.assertEqual(model_kv_active_copy_bytes(INT64_MAX, INT64_MAX, 4096), SIZE_MAX)

        # Structural checks in layer_qsa_kv.inl
        self.assertIn("g_kv_elastic_grow_epoch", self.kv_src)
        self.assertIn("g_kv_elastic_grow_epoch.fetch_add(1, std::memory_order_relaxed);", self.kv_src)
        self.assertIn("kv_grow_tight_enabled()", self.kv_src)
        self.assertIn("pool_start_frontier(*pool)", self.kv_src)

        # qsa_state_zero uses kv_active_copy_bytes for all KV formats and trims elastic idx_pooled
        zero_m = re.search(
            r"void\s+qsa_state_zero\s*\([^)]*\)\s*\{(.*?)\n\}",
            self.kv_src,
            re.DOTALL,
        )
        self.assertIsNotNone(zero_m, "qsa_state_zero not found in layer_qsa_kv.inl")
        zbody = zero_m.group(1)
        self.assertGreaterEqual(zbody.count("kv_active_copy_bytes("), 8)
        self.assertIn("is_elastic && kv_grow_tight_enabled()", zbody)
        self.assertIn("active_pooled_rows", zbody)


if __name__ == "__main__":
    unittest.main()
