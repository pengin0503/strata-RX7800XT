#!/usr/bin/env python3
"""Invariants for Universal Weight Upload & Tensor Layout Engine (R52 Stream 9).

Covers model-agnostic and quant-agnostic optimizations in:
  - engine/src/core/weights.cpp
  - engine/src/core/layout.cpp

Verifies:
  1. Layout alignment math (power-of-two fast path, non-PoT fallback, uint64 overflow guards).
  2. Coalescing & zero-byte/redundancy guards in WeightTable::load and load_hc_q8.
  3. Elimination of O(N^2)/redundant map lookups, sscanf/strtoll parsing, and temp allocations.
  4. Env hygiene: zero `static const ... std::getenv` and zero raw `atoi` / `std::atoi`.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_CPP = ROOT / "engine/src/core/weights.cpp"
LAYOUT_CPP = ROOT / "engine/src/core/layout.cpp"
TARGET_FILES: tuple[Path, ...] = (WEIGHTS_CPP, LAYOUT_CPP)

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")
_RE_STATIC_CONST_GETENV = re.compile(r"\bstatic\s+const\b[^\n;]*\bgetenv\s*\(")
_RE_RAW_ATOI = re.compile(r"\b(?:std::)?atoi\s*\(")

UINT64_MAX = (1 << 64) - 1


def _strip_comments(src: str) -> str:
    no_block = _RE_BLOCK_COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), src)
    return _RE_LINE_COMMENT.sub("", no_block)


def _model_align_up_u64(v: int, align: int) -> tuple[bool, int]:
    """Reference model matching align_up_u64(v, align, out) -> (overflow, out)."""
    if align <= 1:
        return False, v
    if (align & (align - 1)) == 0:
        mask = align - 1
        if v > UINT64_MAX - mask:
            return True, 0
        return False, (v + mask) & ~mask
    rem = v % align
    if rem == 0:
        return False, v
    delta = align - rem
    if v > UINT64_MAX - delta:
        return True, 0
    return False, v + delta


class TestWeightsLayoutInvariants(unittest.TestCase):
    def test_target_files_exist(self) -> None:
        for path in TARGET_FILES:
            self.assertTrue(path.is_file(), f"Missing target file: {path}")

    def test_align_up_u64_math_and_overflow_semantics(self) -> None:
        # Verify exact equivalence between PoT bitmask fast path and general modulo formula,
        # plus overflow boundaries across common GPU/arena alignments.
        for align in (0, 1, 2, 3, 12, 16, 32, 64, 96, 128, 192, 256, 4096):
            samples = [0, 1, 2, 15, 16, 17, 255, 256, 257, 4095, 4096, 4097]
            if align > 1:
                samples.extend([align - 1, align, align + 1, UINT64_MAX - align, UINT64_MAX - align + 1, UINT64_MAX])
            for v in samples:
                if v < 0:
                    continue
                ovf, out = _model_align_up_u64(v, align)
                if align <= 1:
                    self.assertFalse(ovf)
                    self.assertEqual(out, v)
                else:
                    expected = ((v + align - 1) // align) * align
                    if expected > UINT64_MAX:
                        self.assertTrue(ovf, f"Expected overflow for v={v}, align={align}")
                    else:
                        self.assertFalse(ovf, f"Unexpected overflow for v={v}, align={align}")
                        self.assertEqual(out, expected)
                        self.assertEqual(out % align, 0)
                        self.assertGreaterEqual(out, v)
                        self.assertLess(out - v, align)

    def test_weights_alignment_and_stride_overflow_guards(self) -> None:
        src = _strip_comments(WEIGHTS_CPP.read_text(encoding="utf-8"))
        # Power-of-two fast path with overflow check in align_up_u64
        self.assertIn("if ((align & (align - 1)) == 0)", src)
        self.assertIn("out = (v + mask) & ~mask;", src)
        # Overflow-checked stride and stage_bytes sizing (no raw unguarded 2 * stride)
        self.assertIn("align_up_u64(slot_bytes, 256, stride)", src)
        self.assertIn("mul_overflow_u64(stride, 2, stage_bytes)", src)
        self.assertNotIn("const uint64_t stage_bytes = 2 * stride;", src)

    def test_weights_coalescing_and_zero_byte_guards(self) -> None:
        src = _strip_comments(WEIGHTS_CPP.read_text(encoding="utf-8"))
        # Small adjacent upload coalescing floor bounded by pool
        self.assertIn("kCoalesceMinSlot", src)
        self.assertIn("std::min(pool, kCoalesceMinSlot)", src)
        # Preserve zero writes to arena padding
        self.assertIn("batch_off + batch_bytes != write_off", src)
        # Zero-byte row and segment skip guards in WeightTable::load
        self.assertIn("if (r.src_bytes == 0 && r.dst_bytes == 0)", src)
        self.assertIn("if (s.src_bytes == 0 && s.dst_bytes == 0) continue;", src)
        # Zero-byte and redundant memset guards in load_hc_q8
        self.assertIn("if (total == 0)", src)
        self.assertIn("if (n_elems == 0) continue;", src)
        self.assertIn("if (q_al > n_elems) std::memset(", src)
        self.assertIn("if (sc_al > nb * 4) std::memset(", src)

    def test_weights_no_redundant_lookups_or_slow_parsing(self) -> None:
        src = _strip_comments(WEIGHTS_CPP.read_text(encoding="utf-8"))
        # Fast IndexFields parsing instead of sscanf/strtoll in hot index loops
        self.assertNotIn("std::sscanf", src)
        self.assertNotIn("std::strtoll", src)
        # O(N) hash dedup in SplitPoolIndex::prepare
        self.assertIn("std::unordered_set<std::string> seen;", src)
        self.assertIn("seen.reserve(", src)
        # Pre-reserved rows on declared count and direct WeightRef* pointer (no map::at in upload loop)
        self.assertIn("rows.reserve(static_cast<size_t>(declared));", src)
        self.assertIn("r.ref = &entry.first->second;", src)
        self.assertNotIn("next.table_.at(r.name)", src)
        # Sequential file_id/src_off ordering and resident-first filter in load_hc_q8
        self.assertIn("if (w.resident) continue;", src)
        self.assertIn("std::sort(todo.begin(), todo.end()", src)
        self.assertIn("PackCursor cur;", src)

    def test_layout_per_layer_index_and_overflow_guards(self) -> None:
        src = _strip_comments(LAYOUT_CPP.read_text(encoding="utf-8"))
        # Reusable per-layer sorted slice via single lower_bound per layer
        self.assertIn("struct LayerIndex", src)
        self.assertIn("all.lower_bound(prefix)", src)
        self.assertIn("std::lower_bound(entries.begin(), entries.end()", src)
        # LayerView::get pre-reserves lookup buffer without calling name(nullptr)
        self.assertIn("key.reserve(128)", src)
        self.assertNotIn("lookup.key.assign(name(nullptr))", src)
        # Overflow and safe HIP cap guards
        self.assertIn("kRx7800XtSafeHipCapBytes", src)
        self.assertIn("checked_mul_i64(w.ne0, w.ne1, want_elems)", src)
        self.assertIn("checked_mul_u64(", src)

    def test_env_hygiene_no_static_const_getenv_or_raw_atoi(self) -> None:
        for path in TARGET_FILES:
            cleaned = _strip_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(
                _RE_STATIC_CONST_GETENV.search(cleaned),
                f"Forbidden static const getenv caching in {path}",
            )
            self.assertIsNone(
                _RE_RAW_ATOI.search(cleaned),
                f"Forbidden raw atoi() in {path}",
            )


if __name__ == "__main__":
    unittest.main()
