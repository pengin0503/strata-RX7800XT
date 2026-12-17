#!/usr/bin/env python3
"""Invariants for Universal GGUF Reader & Cold Model Loading (R53 Stream 1).

Covers model-agnostic and quant-agnostic optimizations in:
  - engine/src/artifact/gguf_reader.cpp
  - engine/include/strata/artifact/gguf_reader.hpp (read-only verification)

Verifies:
  1. Header-only CLI uses Mapping::OnPayload and preserves STRATA_GGUF_MAIN_DISABLED guard.
  2. Zero-allocation sorted-offset fast path and compact pre-reserved OffsetEntry fallback.
  3. Single block_geometry lookup per tensor, PoT alignment bitmask fast path, and overflow/underflow guards.
  4. Split metadata wire-type validation (meta_is_int_type on split.no / split.count).
  5. O(1) hash indices, pre-reserved containers, and bounds/overflow guards in gguf_reader.hpp.
  6. Env hygiene: zero `static const ... std::getenv` and zero raw `atoi` / `std::atoi`.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GGUF_READER_CPP = ROOT / "engine/src/artifact/gguf_reader.cpp"
GGUF_READER_HPP = ROOT / "engine/include/strata/artifact/gguf_reader.hpp"
TARGET_FILES: tuple[Path, ...] = (GGUF_READER_CPP, GGUF_READER_HPP)

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")
_RE_STATIC_CONST_GETENV = re.compile(r"\bstatic\s+const\b[^\n;]*\bgetenv\s*\(")
_RE_RAW_ATOI = re.compile(r"\b(?:std::)?atoi\s*\(")

UINT64_MAX = (1 << 64) - 1


def _strip_comments(src: str) -> str:
    no_block = _RE_BLOCK_COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), src)
    return _RE_LINE_COMMENT.sub("", no_block)


def _model_is_aligned(offset: int, align: int) -> bool:
    align_is_pot = (align & (align - 1)) == 0
    return ((offset & (align - 1)) == 0) if align_is_pot else ((offset % align) == 0)


def _model_payload_bytes(shape: tuple[int, ...], el: int, by: int) -> int:
    if el <= 0 or by <= 0 or not shape:
        return 0
    if shape[0] % el != 0:
        return 0
    elements = 1
    for d in shape:
        if d == 0 or elements > UINT64_MAX // d:
            return 0
        elements *= d
    if elements == 0:
        return 0
    blocks = elements // el
    if blocks > UINT64_MAX // by:
        return 0
    return blocks * by


class TestGgufReaderInvariants(unittest.TestCase):
    def test_target_files_exist(self) -> None:
        for path in TARGET_FILES:
            self.assertTrue(path.is_file(), f"Missing target file: {path}")

    def test_cli_uses_on_payload_mapping_and_main_guard(self) -> None:
        src = _strip_comments(GGUF_READER_CPP.read_text(encoding="utf-8"))
        self.assertIn("strata::GgufFile::Mapping::OnPayload", src)
        self.assertIn("#ifndef STRATA_GGUF_MAIN_DISABLED", src)
        self.assertIn("#endif", src)
        # Ensure all helper definitions stay inside STRATA_GGUF_MAIN_DISABLED
        guard_pos = src.index("#ifndef STRATA_GGUF_MAIN_DISABLED")
        helper_pos = src.index("payload_bytes_from_geometry")
        self.assertGreater(helper_pos, guard_pos)

    def test_sorted_fast_path_and_compact_unsorted_fallback(self) -> None:
        src = _strip_comments(GGUF_READER_CPP.read_text(encoding="utf-8"))
        # Single-pass sortedness check avoids vector allocation and std::sort on ordered GGUFs
        self.assertIn("bool offsets_sorted = true;", src)
        self.assertIn("if (offsets_sorted)", src)
        # Unsorted fallback uses compact OffsetEntry with pre-reserve
        self.assertIn("struct OffsetEntry", src)
        self.assertIn("std::vector<OffsetEntry> ordered;", src)
        self.assertIn("ordered.reserve(n);", src)
        self.assertNotIn("std::vector<const strata::TensorInfo*> ordered;", src)

    def test_single_geometry_lookup_pot_align_and_overflow_guards(self) -> None:
        src = _strip_comments(GGUF_READER_CPP.read_text(encoding="utf-8"))
        # Single block_geometry lookup per tensor (no redundant tensor_payload_bytes call)
        self.assertIn("strata::block_geometry(t.type, el, by)", src)
        self.assertIn("payload_bytes_from_geometry(t, el, by)", src)
        self.assertNotIn("strata::tensor_payload_bytes(", src)
        # Overflow and underflow guards
        self.assertIn("if (blocks > (std::numeric_limits<uint64_t>::max)() / bb) return 0;", src)
        self.assertIn("t.offset > payload_bytes || nb > payload_bytes - t.offset", src)
        self.assertIn("if (next_off < t.offset)", src)
        # Power-of-two alignment bitmask fast path
        self.assertIn("const bool align_is_pot = (align & (align - 1)) == 0;", src)
        self.assertIn("(offset & (align - 1)) == 0", src)
        # Split metadata wire-type validation
        self.assertIn("strata::meta_is_int_type(no->type)", src)
        self.assertIn("strata::meta_is_int_type(count->type)", src)

    def test_header_o1_indices_prereservation_and_bounds_safety(self) -> None:
        src = _strip_comments(GGUF_READER_HPP.read_text(encoding="utf-8"))
        # O(1) hash indices for tensors in GgufFile and GgufModel
        self.assertIn("std::unordered_map<std::string_view, size_t> tensor_index;", src)
        self.assertIn("h.tensors.reserve((size_t)n_tensors);", src)
        self.assertIn("h.tensor_index.reserve((size_t)n_tensors);", src)
        self.assertIn("index_.reserve(total_tensors);", src)
        # Overflow-safe bounds checks
        self.assertIn("if (n > size_ - pos_)", src)
        self.assertIn("if (n_tensors > (size_ - c.pos()) / min_entry)", src)
        # Bounded warm header cache
        self.assertIn("kMaxHeaderCacheEntries", src)

    def test_alignment_and_payload_bytes_reference_model(self) -> None:
        for align in (1, 2, 16, 32, 64, 96, 128, 256, 4096):
            for off in (0, 1, 15, 16, 31, 32, 64, 96, 127, 128, 4096, UINT64_MAX - align, UINT64_MAX):
                if off < 0:
                    continue
                self.assertEqual(_model_is_aligned(off, align), (off % align) == 0)

        # Q2_0 (64 elems / 18 bytes), BF16 (1 / 2), F32 (1 / 4), overflow & bad-row cases
        self.assertEqual(_model_payload_bytes((64, 4), 64, 18), 72)
        self.assertEqual(_model_payload_bytes((63, 4), 64, 18), 0)
        self.assertEqual(_model_payload_bytes((16,), 1, 2), 32)
        self.assertEqual(_model_payload_bytes((), 1, 4), 0)
        self.assertEqual(_model_payload_bytes((64, 1), 0, 18), 0)
        self.assertEqual(_model_payload_bytes((1 << 63, 4), 1, 4), 0)
        self.assertEqual(_model_payload_bytes((UINT64_MAX,), 1, 2), 0)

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
