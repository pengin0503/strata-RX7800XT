#!/usr/bin/env python3
"""Invariants for Universal Expert Cache, Arena & Warm-Read Pipeline (R54 Stream 10).

Covers model-agnostic and quant-agnostic optimizations in:
  - engine/src/core/expert_cache.cpp
  - engine/src/core/expert_source_arena.inl
  - engine/src/core/expert_source_helpers.inl
  - engine/src/core/expert_source_read_warm.inl

Verifies:
  1. Env hygiene: zero `static const ... std::getenv` and zero raw `atoi` / `std::atoi`.
  2. 16 GiB VRAM safety & Linux 0-SSD write guard preservation.
  3. Zero-byte I/O/transfer/memcpy guards and redundant lock/sync/drain elimination.
  4. O(N) -> O(1) / O(log N) lookup and per-call heap-churn elimination.
  5. Exact equivalence of coalescing and range-overlap fast paths.
"""
from __future__ import annotations

import bisect
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERT_CACHE_CPP = ROOT / "engine/src/core/expert_cache.cpp"
ARENA_INL = ROOT / "engine/src/core/expert_source_arena.inl"
HELPERS_INL = ROOT / "engine/src/core/expert_source_helpers.inl"
READ_WARM_INL = ROOT / "engine/src/core/expert_source_read_warm.inl"

TARGET_FILES: tuple[Path, ...] = (
    EXPERT_CACHE_CPP,
    ARENA_INL,
    HELPERS_INL,
    READ_WARM_INL,
)

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")
_RE_STATIC_CONST_GETENV = re.compile(r"\bstatic\s+const\b[^\n;]*\bgetenv\s*\(")
_RE_RAW_ATOI = re.compile(r"\b(?:std::)?atoi\s*\(")


def _strip_comments(src: str) -> str:
    no_block = _RE_BLOCK_COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), src)
    return _RE_LINE_COMMENT.sub("", no_block)


def _read_stripped(path: Path) -> str:
    return _strip_comments(path.read_text(encoding="utf-8"))


def _coalesce_parts_model(parts: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """Reference model for ExpertCache::fill_slot_queued_parts fallback coalescing.
    Each part is (src_ptr, length, dst_at).
    """
    out: list[tuple[int, int, int]] = []
    n = len(parts)
    i = 0
    while i < n:
        src_p, run_n, dst_at = parts[i]
        if run_n == 0:
            i += 1
            continue
        j = i + 1
        while j < n:
            jp, jn, jat = parts[j]
            if jn == 0:
                j += 1
                continue
            if jp == src_p + run_n and jat == dst_at + run_n:
                run_n += jn
                j += 1
            else:
                break
        out.append((src_p, run_n, dst_at))
        i = j
    return out


def _pin_range_of(pin_starts: list[int], pin_ends: list[int], off: int, length: int) -> int:
    if not pin_starts:
        return -1
    idx = bisect.bisect_right(pin_starts, off)
    if idx == 0:
        return -1
    i = idx - 1
    return i if (length <= pin_ends[i] and off <= pin_ends[i] - length) else -1


def _layer_pcie_fast(
    n_layers: int,
    n_expert: int,
    blob_bytes: list[int],
    strides: list[int],
    layer_offsets: list[int],
    pin_starts: list[int],
    pin_ends: list[int],
) -> list[int]:
    out = [0] * n_layers
    if not pin_starts:
        return out
    for l in range(n_layers):
        bb = blob_bytes[l]
        step = strides[l]
        if step == 0:
            continue
        layer_lo = layer_offsets[l]
        layer_hi = layer_lo + step * n_expert
        idx = bisect.bisect_right(pin_ends, layer_lo)
        if idx == len(pin_ends):
            break
        if pin_starts[idx] >= layer_hi:
            continue
        e_start = (pin_starts[idx] - layer_lo) // step if pin_starts[idx] > layer_lo else 0
        for e in range(e_start, n_expert):
            off = layer_lo + e * step
            if _pin_range_of(pin_starts, pin_ends, off, bb) >= 0:
                out[l] = 1
                break
    return out


class TestExpertCacheArenaInvariants(unittest.TestCase):
    def test_target_files_exist(self) -> None:
        for path in TARGET_FILES:
            self.assertTrue(path.is_file(), f"Missing target file: {path}")

    def test_env_hygiene_zero_static_const_getenv_and_zero_raw_atoi(self) -> None:
        for path in TARGET_FILES:
            code = _read_stripped(path)
            self.assertIsNone(
                _RE_STATIC_CONST_GETENV.search(code),
                f"Forbidden static const getenv in {path.name}",
            )
            self.assertIsNone(
                _RE_RAW_ATOI.search(code),
                f"Forbidden raw atoi() in {path.name}",
            )

    def test_expert_cache_invariants(self) -> None:
        code = _read_stripped(EXPERT_CACHE_CPP)
        # 16 GiB RX 7800 XT Safe HIP cap guards intact
        self.assertIn("kRx7800XtLinuxDisplaySafeHipCapBytes", code)
        self.assertIn("kRx7800XtLinuxHeadlessSafeHipCapBytes", code)
        # Zero-byte cudaMemset guard in open_storage
        self.assertIn("if (want > 0 && cudaMemset(base_, 0, (size_t) want) != cudaSuccess)", code)
        # Skip redundant H2D drain in close() when no arena is mapped
        self.assertIn("if (base_ != nullptr || vmm_ || !segs_.empty())", code)
        # Avoid per-hit getenv in admit() when already resident and LFU registry is inactive
        self.assertIn("if (reg.any_active.load(std::memory_order_relaxed) && expert_cache_lfu_guard_enabled())", code)
        # Zero-byte guard and contiguous-part coalescing in fill_slot_queued_parts
        self.assertIn("if (total == 0) return true;", code)
        self.assertIn("parts[j].p == src_p + run_n && parts[j].at == dst_at + run_n", code)
        # Reusable thread_local verify_slot buffer instead of per-call allocation
        self.assertIn("thread_local std::vector<uint8_t> got;", code)
        self.assertNotIn("std::vector<uint8_t> got((size_t) nb);", code)

    def test_arena_invariants_and_zero_ssd_safety(self) -> None:
        code = _read_stripped(ARENA_INL)
        # Linux 0-SSD write guard must remain intact
        self.assertIn("STRATA_ALLOW_ARENA_MMAP_WRITE", code)
        self.assertIn("read-only NVMe 0 B write guard", code)
        # Reuse initial size check instead of opening experts.bin a third time
        self.assertIn("existing_file_bytes", code)
        self.assertIn("const uint64_t have = existing_file_bytes;", code)
        # O(1) shard dedup via unordered_set instead of O(N^2) std::find
        self.assertIn("std::unordered_set<std::string> seen_files;", code)
        self.assertNotIn("std::find(files.begin(), files.end(), f)", code)
        # O(n_layers * log R) layer_pcie_ population
        self.assertIn("std::upper_bound(pin_end_.begin(), pin_end_.end(), layer_lo)", code)
        # Zero-copy slice_starts iteration + reserve
        self.assertIn("dev_slice_.reserve(starts_n);", code)
        self.assertNotIn("std::vector<uint64_t> starts = a->slice_bytes > 0", code)
        # Zero-byte guards and single blob_offset calculation in prefetch/release
        self.assertIn("const uint64_t bb = lay.blob_bytes(layer);\n    if (bb == 0) return;", code)
        self.assertIn("const uint64_t bb = lay.blob_bytes(layer);\n    if (bb == 0) return 0;", code)
        # Empty fast-path in pin_range_of
        self.assertIn("if (pin_start_.empty()) return -1;", code)
        # Single layout lookup in device_alias non-ranges path
        self.assertNotIn("if (dev_slice_.empty() || !pinned(layer, expert)) return nullptr;", code)

    def test_helpers_invariants(self) -> None:
        code = _read_stripped(HELPERS_INL)
        # Divide-by-zero guard in numa_slice_ranges
        self.assertIn("if (page == 0) page = 4096;", code)
        # O(1) generation-stamped duplicate detection for large lend regions
        self.assertIn("if (regions.empty()) return 0;", code)
        self.assertIn("std::vector<uint32_t> seen_gen;", code)
        # No unconditional std::string heap allocation in split_lend_reserve_percent
        self.assertNotIn("const std::string v(env);", code)
        self.assertIn('std::strcmp(env, "full") == 0', code)
        # Stack-buffered fread instead of istreambuf_iterator / ostringstream
        self.assertNotIn("std::istreambuf_iterator<char>", code)
        self.assertNotIn("std::ostringstream stat_text;", code)
        # Hoisted root_str / mroot_str in host_available_memory
        self.assertIn("const std::string root_str = root.string();", code)
        self.assertIn("const std::string mroot_str = mroot.string();", code)
        # O(log R) partition_point start in touch_step
        self.assertGreaterEqual(code.count("std::partition_point("), 2)
        # O(1) unordered_set + early exit in file_tier_probe
        self.assertIn("std::unordered_set<uint64_t> used;", code)
        self.assertNotIn("std::find(used.begin(), used.end(), off)", code)
        self.assertIn("if (res > max_res) break;", code)

    def test_read_warm_invariants(self) -> None:
        code = _read_stripped(READ_WARM_INL)
        # Sorted-input fast path in read_direct
        self.assertIn("bool already_sorted = true;", code)
        self.assertIn("if (!already_sorted)", code)
        # Zero-byte guards in read_direct
        self.assertIn("if (r.size == 0) { sc.got[0] = 0; }", code)
        self.assertIn("if (sc.req[x.req].final || x.n == 0) continue;", code)
        # Batched atomic warm_count_ update + empty-span guard in warm()
        self.assertIn("if (warmed > 0) warm_count_.fetch_add(warmed, std::memory_order_relaxed);", code)
        self.assertIn("if (!spans.empty()) madvise_coalesced_willneed(spans);", code)
        # Zero-byte guards in copy_blob, copy_blobs, release
        self.assertIn("if (bytes == 0) return true;", code)
        self.assertIn("if (n == 0) return true;", code)
        self.assertIn("if (lbytes == 0) continue;", code)
        self.assertIn("if (bb == 0) return 0;", code)
        self.assertIn("if (rb == 0 || role_ptr_[i] == nullptr) continue;", code)

    def test_coalesce_parts_model_bit_exact(self) -> None:
        cases = [
            [(100, 0, 0), (200, 0, 0)],
            [(1000, 64, 0), (1064, 128, 64), (1192, 64, 192)],
            [(1000, 64, 0), (0, 0, 64), (1064, 128, 64), (5000, 32, 192)],
            [(1000, 64, 0), (1064, 64, 128)],  # contiguous src, non-contiguous dst -> must NOT merge
            [(1000, 64, 0), (2000, 64, 64)],   # non-contiguous src, contiguous dst -> must NOT merge
        ]
        for parts in cases:
            expected_bytes: dict[int, int] = {}
            for src_p, length, dst_at in parts:
                for off in range(length):
                    expected_bytes[dst_at + off] = src_p + off
            coalesced = _coalesce_parts_model(parts)
            actual_bytes: dict[int, int] = {}
            for src_p, length, dst_at in coalesced:
                self.assertGreater(length, 0)
                for off in range(length):
                    actual_bytes[dst_at + off] = src_p + off
            self.assertEqual(actual_bytes, expected_bytes)

    def test_layer_pcie_fast_matches_bruteforce(self) -> None:
        n_layers = 8
        n_expert = 16
        blob_bytes = [3000 + l * 256 for l in range(n_layers)]
        strides = [((b + 4095) // 4096) * 4096 for b in blob_bytes]
        layer_offsets: list[int] = []
        cur = 0
        for l in range(n_layers):
            layer_offsets.append(cur)
            cur += strides[l] * n_expert

        pin_sets = [
            ([], []),
            ([layer_offsets[0]], [layer_offsets[0] + strides[0]]),
            ([layer_offsets[3] + 5 * strides[3]], [layer_offsets[3] + 7 * strides[3]]),
            (
                [layer_offsets[1] + 2 * strides[1], layer_offsets[6] + 15 * strides[6]],
                [layer_offsets[1] + 3 * strides[1], layer_offsets[6] + 16 * strides[6]],
            ),
            # Partial/trimmed range smaller than blob_bytes -> should NOT mark layer pinned
            ([layer_offsets[2]], [layer_offsets[2] + blob_bytes[2] - 1]),
        ]
        for ps, pe in pin_sets:
            fast = _layer_pcie_fast(n_layers, n_expert, blob_bytes, strides, layer_offsets, ps, pe)
            brute = []
            for l in range(n_layers):
                hit = 0
                for e in range(n_expert):
                    off = layer_offsets[l] + e * strides[l]
                    if _pin_range_of(ps, pe, off, blob_bytes[l]) >= 0:
                        hit = 1
                        break
                brute.append(hit)
            self.assertEqual(fast, brute)


if __name__ == "__main__":
    unittest.main()
