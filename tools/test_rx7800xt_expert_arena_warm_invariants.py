#!/usr/bin/env python3
"""Invariants and property checks for R59 Stream 8:
  - engine/src/core/expert_source_arena.inl
  - engine/src/core/expert_source_helpers.inl
  - engine/src/core/expert_source_read_warm.inl

Verifies:
  1. Env hygiene: zero `static ... getenv`, zero raw `atoi`, and ERANGE/isfinite-safe parsing.
  2. Arena safety: overflow-safe geometry & byte/arena calculations, 0-SSD write guard,
     zero-byte guards, and complete `close()` teardown with `shrink_to_fit()`.
  3. Helper safety: `wait_for_ram` termination guard, saturating/overflow-safe byte math,
     and vector/string capacity reservations on cold paths.
  4. Warm-read & direct-I/O safety: null-pointer, bounds, fd, and int64 offset overflow guards,
     zero-page guards, and skip of redundant prefetches on direct-to-final windows.
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rx7800xt_test_helpers import (
    REPO_ROOT as ROOT,
    assert_env_hygiene,
    extract_function_body,
    read_repo_text,
    strip_cpp_comments,
)

CORE = ROOT / "engine" / "src" / "core"
ARENA_INL = CORE / "expert_source_arena.inl"
HELPERS_INL = CORE / "expert_source_helpers.inl"
READ_WARM_INL = CORE / "expert_source_read_warm.inl"
OWNED_FILES: tuple[Path, ...] = (ARENA_INL, HELPERS_INL, READ_WARM_INL)

U64_MAX = (1 << 64) - 1


def _fn(path: Path, sig: str) -> str:
    return extract_function_body(strip_cpp_comments(read_repo_text(path)), sig, literal=True, include_signature=True)


def _numa_slice_ranges_model(slot_off: int, roles: tuple[int, int, int], slc: int, page: int = 4096) -> list[tuple[int, int]]:
    if page == 0:
        page = 4096
    pow2 = (page & (page - 1)) == 0
    mask = page - 1
    start = slot_off
    out: list[tuple[int, int]] = []
    for rb in roles:
        half = rb >> 1
        mid = U64_MAX if start > U64_MAX - half else start + half
        end = U64_MAX if start > U64_MAX - rb else start + rb
        if pow2:
            mid_up = (U64_MAX & ~mask) if mid > U64_MAX - mask else ((mid + mask) & ~mask)
            if slc == 0:
                out.append((start & ~mask, mid_up))
            else:
                lo, hi = mid_up, end & ~mask
                out.append((lo, hi) if hi > lo else (lo, lo))
        else:
            mid_up = (U64_MAX // page * page) if mid > U64_MAX - (page - 1) else ((mid + page - 1) // page * page)
            if slc == 0:
                out.append((start // page * page, mid_up))
            else:
                lo, hi = mid_up, end // page * page
                out.append((lo, hi) if hi > lo else (lo, lo))
        start = end
    return out


def _wait_for_ram_model(need: int, max_wait_s: float, step_s: float, samples: list[int]) -> tuple[bool, float, int]:
    idx = 0
    avail = samples[idx]
    waited = 0.0
    if not (max_wait_s > 0.0) or not (step_s > 0.0) or not math.isfinite(max_wait_s) or not math.isfinite(step_s):
        return avail >= need, waited, avail
    while avail < need and waited < max_wait_s:
        waited += step_s
        idx = min(idx + 1, len(samples) - 1)
        avail = samples[idx]
    return avail >= need, waited, avail


class TestR59Stream8EnvAndParsing(unittest.TestCase):
    def test_zero_static_getenv_and_zero_raw_atoi(self) -> None:
        assert_env_hygiene(self, OWNED_FILES)

    def test_erange_and_finite_checks_in_parsers(self) -> None:
        for sig in (
            "inline bool parse_env_long(",
            "uint64_t meminfo_bytes(",
            "bool parse_cgroup_memory_stat_text(",
            "inline bool parse_meminfo_kb_line(",
            "int split_lend_reserve_percent(",
        ):
            body = _fn(HELPERS_INL, sig)
            self.assertIn("errno = 0;", body, f"Missing errno reset in {sig}")
            self.assertIn("ERANGE", body, f"Missing ERANGE check in {sig}")

        arena_open = _fn(ARENA_INL, "bool ArenaExpertSource::open(")
        self.assertIn("std::isfinite(v)", arena_open)


class TestR59Stream8ArenaSafety(unittest.TestCase):
    def test_overflow_safe_geometry_and_arena_size_checks(self) -> None:
        body = _fn(ARENA_INL, "bool ArenaExpertSource::open(")
        self.assertIn("n_layers <= 0 || n_expert <= 0", body)
        self.assertIn("std::numeric_limits<int64_t>::max() / (uint64_t) n_expert", body)
        self.assertIn("want > std::numeric_limits<uint64_t>::max() - (uint64_t) blob", body)
        self.assertIn("const uint64_t packed_arena_bytes = want + (uint64_t) blob;", body)
        self.assertIn("const uint64_t reserve_bytes = arena_bytes + (uint64_t) blob;", body)
        self.assertIn("packed_arena_bytes <= std::numeric_limits<uint64_t>::max() - (2ull << 30)", body)
        # Linux 0-SSD write guard remains intact
        self.assertIn("STRATA_ALLOW_ARENA_MMAP_WRITE", body)
        self.assertIn("read-only NVMe 0 B write guard", body)
        # Zero-byte guards for mmap write and pin_ranges
        self.assertIn("want == 0 || std::fwrite(", body)
        self.assertIn("if (ok && blob > 0)", body)
        self.assertIn("if (r.second == 0) continue;", body)

    def test_close_resets_state_and_shrinks_buffers(self) -> None:
        close_fn = _fn(ARENA_INL, "void ArenaExpertSource::close()")
        for token in (
            "inputs_.shrink_to_fit();",
            "dev_slice_.clear();",
            "dev_slice_.shrink_to_fit();",
            "slice_bytes_ = 0;",
            "pinned_bytes_ = 0;",
            "ranges_ = false;",
            "padded_ = false;",
            "pad_.dst_off.clear();",
            "pad_.dst_off.shrink_to_fit();",
            "pad_.blob.shrink_to_fit();",
            "pad_.stride.shrink_to_fit();",
            "pad_.total = 0;",
            "pin_start_.clear();",
            "pin_start_.shrink_to_fit();",
            "pin_end_.shrink_to_fit();",
            "pin_dev_.shrink_to_fit();",
            "layer_pcie_.clear();",
            "layer_pcie_.shrink_to_fit();",
            "note_.shrink_to_fit();",
            "ram_warning_.shrink_to_fit();",
            "ram_short_ = false;",
        ):
            self.assertIn(token, close_fn, f"ArenaExpertSource::close missing {token}")
        # Must NOT clear pre-open configuration fields (open() calls close() first)
        self.assertNotIn("pin_pairs_.clear()", close_fn)
        self.assertNotIn("gguf_.clear()", close_fn)

    def test_arena_hot_methods_zero_byte_and_overflow_guards(self) -> None:
        pf = _fn(ARENA_INL, "void ArenaExpertSource::prefetch(")
        rel = _fn(ARENA_INL, "uint64_t ArenaExpertSource::release(")
        pin = _fn(ARENA_INL, "bool ArenaExpertSource::pinned(")
        da = _fn(ARENA_INL, "const uint8_t* ArenaExpertSource::device_alias(")
        self.assertIn("if (boff > map_bytes_ || bb > map_bytes_ - boff) return;", pf)
        self.assertIn("if (boff > map_bytes_ || bb > map_bytes_ - boff || boff > std::numeric_limits<uint64_t>::max() - 4095ull) return 0;", rel)
        self.assertIn("if (bb == 0) return false;", pin)
        self.assertEqual(da.count("if (bb == 0) return nullptr;"), 2)


class TestR59Stream8HelpersSafety(unittest.TestCase):
    def test_wait_for_ram_and_overflow_safe_helpers(self) -> None:
        wfr = _fn(HELPERS_INL, "bool wait_for_ram(")
        self.assertIn("!(step_s > 0.0) || !std::isfinite(max_wait_s) || !std::isfinite(step_s)", wfr)

        hint = _fn(HELPERS_INL, "std::string page_cache_hint(")
        self.assertIn("cached > std::numeric_limits<uint64_t>::max() - buffers", hint)

        nsr = _fn(HELPERS_INL, "std::array<std::pair<uint64_t, uint64_t>, 3> numa_slice_ranges(")
        self.assertIn("constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();", nsr)

        hm = _fn(HELPERS_INL, "bool host_available_memory(")
        self.assertIn("stat_text.reserve(2048);", hm)

        init_fn = _fn(HELPERS_INL, "void init(const std::vector<uint64_t>& offsets")
        self.assertIn("r0 > std::numeric_limits<uint64_t>::max() - r1", init_fn)
        self.assertIn("all.reserve(offsets.size());", init_fn)

        chk = _fn(HELPERS_INL, "void check_room(uint64_t reserve_share)")
        self.assertIn("slice_bytes[k] > std::numeric_limits<uint64_t>::max() - reserve_share", chk)

        probe = _fn(HELPERS_INL, "bool file_tier_probe(")
        self.assertIn("th.reserve((size_t) nthreads);", probe)


class TestR59Stream8ReadWarmSafety(unittest.TestCase):
    def test_read_direct_null_bounds_fd_and_offset_guards(self) -> None:
        rd = _fn(READ_WARM_INL, "bool FileExpertSource::read_direct(")
        self.assertIn("if (fills == nullptr) return false;", rd)
        self.assertIn("if (n > std::numeric_limits<size_t>::max() / per_fill) return false;", rd)
        self.assertIn("if (fd < 0) return false;", rd)
        self.assertIn("r.a0 > (uint64_t) std::numeric_limits<int64_t>::max() - r.size", rd)
        self.assertIn("if (!sc.req[nxt.req].final && nxt.n > 0)", rd)

    def test_warm_cached_share_copy_and_release_guards(self) -> None:
        warm = _fn(READ_WARM_INL, "void FileExpertSource::warm(")
        self.assertIn("if (experts == nullptr || n <= 0 || layer < 0 || layer >= n_layers_) return;", warm)
        self.assertIn("role_base + 2 >= role_bytes_.size() || role_base + 2 >= role_ptr_.size()", warm)

        cs = _fn(READ_WARM_INL, "double FileExpertSource::cached_share(")
        self.assertIn("n_layers_ > std::numeric_limits<int64_t>::max() / n_expert_", cs)
        self.assertIn("if (np == 0) continue;", cs)

        cb = _fn(READ_WARM_INL, "bool FileExpertSource::copy_blob(")
        self.assertIn("(size_t) layer >= layer_blob_bytes_.size()", cb)

        cbs = _fn(READ_WARM_INL, "bool FileExpertSource::copy_blobs(")
        self.assertIn("if (layers == nullptr || experts == nullptr || dst == nullptr) return false;", cbs)
        self.assertIn("bytes > std::numeric_limits<uint64_t>::max() - lbytes", cbs)

        rel = _fn(READ_WARM_INL, "uint64_t FileExpertSource::release(")
        self.assertIn("if ((size_t) layer >= layer_blob_bytes_.size()) return 0;", rel)
        self.assertIn("if (i >= role_bytes_.size() || i >= role_ptr_.size()) continue;", rel)


class TestR59Stream8PropertyModels(unittest.TestCase):
    def test_numa_slice_ranges_no_wrap_and_exact_partition(self) -> None:
        # Normal aligned and unaligned offsets: slice 0 rounds outward, slice 1 inward, no overlap
        for slot_off in (0, 512, 4096, 1 << 20):
            roles = (12000, 12000, 16000)
            s0 = _numa_slice_ranges_model(slot_off, roles, 0, 4096)
            s1 = _numa_slice_ranges_model(slot_off, roles, 1, 4096)
            for (lo0, hi0), (lo1, hi1) in zip(s0, s1):
                self.assertLessEqual(lo0, hi0)
                self.assertLessEqual(hi0, lo1)
                self.assertLessEqual(lo1, hi1)
                self.assertEqual(lo0 % 4096, 0)
                self.assertEqual(hi0 % 4096, 0)
                self.assertEqual(lo1 % 4096, 0)
                self.assertEqual(hi1 % 4096, 0)

        # Near-U64_MAX inputs must saturate without wrapping below slot_off
        near_max = U64_MAX - 2048
        for page in (4096, 6000):
            s0 = _numa_slice_ranges_model(near_max, (8192, 8192, 8192), 0, page)
            s1 = _numa_slice_ranges_model(near_max, (8192, 8192, 8192), 1, page)
            for lo, hi in s0 + s1:
                self.assertLessEqual(lo, hi)
                self.assertLessEqual(hi, U64_MAX)

    def test_wait_for_ram_termination_on_invalid_steps(self) -> None:
        for bad_step in (0.0, -1.0, float("nan"), float("inf")):
            ok, waited, avail = _wait_for_ram_model(100, 20.0, bad_step, [10, 200])
            self.assertFalse(ok)
            self.assertEqual(waited, 0.0)
            self.assertEqual(avail, 10)
        ok, waited, avail = _wait_for_ram_model(100, 2.0, 0.5, [10, 50, 120])
        self.assertTrue(ok)
        self.assertAlmostEqual(waited, 1.0)
        self.assertEqual(avail, 120)


if __name__ == "__main__":
    unittest.main()
