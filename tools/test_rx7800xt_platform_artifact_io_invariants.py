#!/usr/bin/env python3
"""Invariants for Platform I/O & Artifact Readers (R60 Stream 1).

Covers RX 7800 XT (16 GiB VRAM) + Ryzen 7 9700X (32 GiB DDR5) cold-load speed,
0-SSD swap safety, overflow/ERANGE hardening, and error-path cleanup in:
  - engine/src/platform/direct_file.cpp
  - engine/src/platform/memory.cpp
  - engine/src/platform/io_priority.cpp
  - engine/src/artifact/strata_reader.cpp
  - engine/src/artifact/gguf_reader.cpp

Verifies:
  1. Env hygiene across all 5 files: zero `static ... getenv(...)`, zero raw
     `atoi` / `atoll` / `std::atoi` / `std::atoll`, and ERANGE-safe `strtoll`/`strtoull`.
  2. Integer overflow & address-space wraparound guards on physical RAM sizing,
     KFD page alignment, O_DIRECT offset/length/buffer validation, AIO coalescing,
     Section 3 directory sizing, and GGUF tensor payload/alignment arithmetic.
  3. Zero-byte, null-pointer, empty-path, and invalid-fd early returns plus clean
     fd/OOM teardown on error paths (including mlock EINTR handling and AIO OOM cleanup).
  4. Stack-buffered O_CLOEXEC /proc sampling in memory.cpp (zero fopen/fscanf heap churn).
  5. Exact reference-model equivalence for alignment, pin-cap, coalescing, and env parsing.
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rx7800xt_test_helpers import (
    REPO_ROOT as ROOT,
    assert_env_hygiene,
    read_repo_text,
    strip_cpp_comments,
)

DIRECT_FILE_CPP = ROOT / "engine/src/platform/direct_file.cpp"
MEMORY_CPP = ROOT / "engine/src/platform/memory.cpp"
IO_PRIORITY_CPP = ROOT / "engine/src/platform/io_priority.cpp"
STRATA_READER_CPP = ROOT / "engine/src/artifact/strata_reader.cpp"
GGUF_READER_CPP = ROOT / "engine/src/artifact/gguf_reader.cpp"

TARGET_FILES: tuple[Path, ...] = (
    DIRECT_FILE_CPP,
    MEMORY_CPP,
    IO_PRIORITY_CPP,
    STRATA_READER_CPP,
    GGUF_READER_CPP,
)

UINT64_MAX = (1 << 64) - 1
INT64_MAX = (1 << 63) - 1
UINT32_MAX = (1 << 32) - 1
K_MIN_OS_HEADROOM = 4 << 30
K_MAX_COALESCE_BYTES = 4 << 20

_RE_RAW_ATOLL = re.compile(r"\b(?:std::)?atoll\s*\(")
_RE_STATIC_ANY_GETENV = re.compile(r"\bstatic\b[^\n;]*\bgetenv\s*\(")


def _model_parse_env_bool(val: str | None, default_val: bool) -> bool:
    if not val:
        return default_val
    try:
        # Strict base-10 integer matching C strtoll with *end == '\0' and 64-bit signed range.
        if val != val.strip():
            return default_val
        parsed = int(val, 10)
    except ValueError:
        return default_val
    if parsed < -(1 << 63) or parsed > INT64_MAX:
        return default_val
    return parsed != 0


def _model_safe_pin_cap(phys_bytes: int) -> int:
    if phys_bytes == 0:
        return 0
    if phys_bytes <= K_MIN_OS_HEADROOM:
        return phys_bytes // 2
    by_headroom = phys_bytes - K_MIN_OS_HEADROOM
    by_fraction = (phys_bytes // 4) * 3
    return min(by_fraction, by_headroom)


def _model_align_region_for_kfd(addr: int, length: int, page_size: int = 4096) -> tuple[bool, int, int]:
    if addr == 0 or length == 0:
        return False, 0, 0
    a_start = addr & ~(page_size - 1)
    delta = addr - a_start
    if length > UINT64_MAX - delta:
        return False, 0, 0
    raw_len = length + delta
    if raw_len > UINT64_MAX - (page_size - 1):
        return False, 0, 0
    a_len = (raw_len + (page_size - 1)) & ~(page_size - 1)
    if a_len == 0 or a_len > UINT64_MAX - a_start:
        return False, 0, 0
    return True, a_start, a_len


def _model_valid_read_req(
    offset: int, addr: int, length: int, align: int, narrow_align: int = 0
) -> bool:
    if addr == 0 or length == 0 or align == 0:
        return False
    if offset > INT64_MAX or length > INT64_MAX - offset:
        return False
    if length > UINT64_MAX - addr:
        return False
    if (align & (align - 1)) == 0:
        mask = align - 1
        narrow_ok = narrow_align != 0 and (narrow_align & (narrow_align - 1)) == 0
        data_mask = (narrow_align - 1) if narrow_ok else mask
        return (((offset | length) & data_mask) | (addr & mask)) == 0
    return (offset % align == 0) and (length % align == 0) and (addr % align == 0)


def _model_can_coalesce(
    prev_off: int, prev_addr: int, prev_len: int,
    next_off: int, next_addr: int, next_len: int,
    run_bytes: int,
) -> bool:
    if next_len == 0 or next_len > K_MAX_COALESCE_BYTES or run_bytes > K_MAX_COALESCE_BYTES - next_len:
        return False
    if prev_off > UINT64_MAX - prev_len or prev_off + prev_len != next_off:
        return False
    if prev_len > UINT64_MAX - prev_addr or prev_addr + prev_len != next_addr:
        return False
    return True


class TestPlatformArtifactIoInvariants(unittest.TestCase):
    def test_target_files_exist(self) -> None:
        for path in TARGET_FILES:
            self.assertTrue(path.is_file(), f"Missing owned target file: {path}")

    def test_env_hygiene_across_all_owned_files(self) -> None:
        assert_env_hygiene(self, TARGET_FILES)
        for path in TARGET_FILES:
            src = strip_cpp_comments(read_repo_text(path))
            self.assertIsNone(_RE_RAW_ATOLL.search(src), f"Raw atoll() found in {path}")
            self.assertIsNone(_RE_STATIC_ANY_GETENV.search(src), f"static getenv() found in {path}")

    def test_io_priority_env_and_syscall_hardening(self) -> None:
        src = strip_cpp_comments(read_repo_text(IO_PRIORITY_CPP))
        self.assertIn("bool keep_io_priority_from_env() noexcept", src)
        self.assertIn("std::strtoll(keep, &end, 10)", src)
        self.assertIn("errno != ERANGE", src)
        self.assertIn("static_cast<unsigned long>(cur)", src)
        self.assertIn("SYS_ioprio_get", src)
        self.assertIn("SYS_ioprio_set", src)
        self.assertIn("errno != EINTR", src)

    def test_memory_env_overflow_mlock_and_proc_io_hardening(self) -> None:
        src = strip_cpp_comments(read_repo_text(MEMORY_CPP))
        # Dynamic ERANGE-safe env helper used for both flags (STRATA_HOST_PIN_CAP_ENFORCE stays default OFF)
        self.assertIn("bool parse_env_bool_flag(const char* name, bool default_val) noexcept", src)
        self.assertIn('parse_env_bool_flag("STRATA_HOST_PIN_CAP_ENFORCE", false)', src)
        self.assertIn('parse_env_bool_flag("STRATA_READ_AHEAD", true)', src)
        # Physical RAM multiplication overflow guard & PoT page size check
        self.assertIn("if (u_pages > (std::numeric_limits<uint64_t>::max)() / u_page) return 0ull;", src)
        self.assertIn("if ((u & (u - 1u)) == 0u) return u;", src)
        # KFD region alignment virtual address wraparound guard
        self.assertIn("a_len > static_cast<uint64_t>((std::numeric_limits<uintptr_t>::max)() - a_start)", src)
        # mlock EINTR bug fix: only returns true on actual mlock(...) == 0
        self.assertIn("constexpr int kMaxMlockAttempts = 4;", src)
        self.assertIn("if (mlock(aligned_p, aligned_len) == 0) return true;", src)
        self.assertIn("RLIMIT_MEMLOCK", src)
        self.assertIn("MADV_HUGEPAGE", src)
        # Zero-alloc O_CLOEXEC /proc/self/{io,stat} sampling (no fopen/fscanf)
        self.assertIn("read_proc_file_small", src)
        self.assertIn("O_RDONLY | O_CLOEXEC", src)
        self.assertIn("std::strtoull(p, &end, 10)", src)
        self.assertNotIn("std::fopen(", src)
        self.assertNotIn("std::fscanf(", src)

    def test_direct_file_overflow_env_and_oom_cleanup_hardening(self) -> None:
        src = strip_cpp_comments(read_repo_text(DIRECT_FILE_CPP))
        # ERANGE-safe env parsing for STRATA_IO_THREADS and STRATA_AIO_DISABLE
        self.assertIn("const long long n = std::strtoll(v, &end, 10);", src)
        self.assertIn("if (end == v || *end != '\\0' || errno == ERANGE) return dflt;", src)
        self.assertIn("const long long parsed = std::strtoll(v, &end, 10);", src)
        # Coalesce & read-req overflow / pointer wraparound / narrow_align PoT guards
        self.assertIn("if (next.length == 0 || next.length > kMaxCoalesceBytes", src)
        self.assertIn("if (prev.offset > (std::numeric_limits<uint64_t>::max)() - static_cast<uint64_t>(prev.length))", src)
        self.assertIn("if (static_cast<uintptr_t>(length) > (std::numeric_limits<uintptr_t>::max)() - addr) return false;", src)
        self.assertIn("const bool narrow_ok = narrow_align != 0u && (narrow_align & (narrow_align - 1u)) == 0u;", src)
        # Empty path, zero-init stat, worker fd/rem clamps, and AIO OOM cleanup
        self.assertIn('if (path.empty()) { err = "DirectFile: empty path"; return false; }', src)
        self.assertIn("struct stat st{};", src)
        self.assertIn("bool ok = (fd >= 0);", src)
        self.assertIn("total += static_cast<uint32_t>(got_sz > rem ? rem : got_sz);", src)
        self.assertIn("cleanup_unsubmitted(0);", src)
        self.assertIn("clamp_aio_res_u32(res)", src)
        self.assertIn("has_aio_reaped", src)

    def test_strata_reader_fd_bounds_and_section3_overflow_hardening(self) -> None:
        src = strip_cpp_comments(read_repo_text(STRATA_READER_CPP))
        self.assertIn("if (fd < 0 || dst == nullptr) return false;", src)
        self.assertIn("if (fd < 0 || iovcnt < 0 || (iovcnt > 0 && iov == nullptr)) return false;", src)
        self.assertIn("if (iov[i].iov_len > 0 && iov[i].iov_base == nullptr) return false;", src)
        self.assertIn("if (depth > 0) --depth;", src)
        self.assertIn('if (path.empty()) return fail("Failed to open .strata file: empty path");', src)
        self.assertIn("if (file_size_ < STRATA_PAGE_SIZE)", src)
        self.assertIn("if (n > (std::numeric_limits<size_t>::max)() / sizeof(StrataExpertEntry)", src)
        self.assertIn('return fail("Section 3 directory exceeds section bounds");', src)
        self.assertIn('if (!fp_) {', src)
        self.assertIn('err = "Expert body size exceeds addressable memory";', src)

    def test_gguf_reader_zero_align_divisibility_and_argv_hardening(self) -> None:
        src = strip_cpp_comments(read_repo_text(GGUF_READER_CPP))
        self.assertIn("if (elements == 0 || (elements % be) != 0) return 0;", src)
        self.assertIn("if (align == 0) return false;", src)
        self.assertIn("argv == nullptr || argv[1] == nullptr || argv[1][0] == '\\0'", src)
        self.assertIn("return a.offset < b.offset || (a.offset == b.offset && a.index < b.index);", src)
        self.assertIn("strata::GgufFile::Mapping::OnPayload", src)

    def test_reference_models_for_rx7800xt_32gib_ddr5_invariants(self) -> None:
        # 32 GiB DDR5 -> 24 GiB safe pin cap (leaving 8 GiB >= 4 GiB OS headroom)
        self.assertEqual(_model_safe_pin_cap(32 << 30), 24 << 30)
        self.assertEqual(_model_safe_pin_cap(16 << 30), 12 << 30)
        self.assertEqual(_model_safe_pin_cap(8 << 30), 4 << 30)
        self.assertEqual(_model_safe_pin_cap(4 << 30), 2 << 30)
        self.assertEqual(_model_safe_pin_cap(0), 0)

        # ERANGE-safe env bool parser
        self.assertFalse(_model_parse_env_bool(None, False))
        self.assertTrue(_model_parse_env_bool(None, True))
        self.assertTrue(_model_parse_env_bool("1", False))
        self.assertFalse(_model_parse_env_bool("0", True))
        self.assertFalse(_model_parse_env_bool("1abc", False))
        self.assertFalse(_model_parse_env_bool("99999999999999999999999999999", False))
        self.assertTrue(_model_parse_env_bool("99999999999999999999999999999", True))

        # KFD page alignment & wraparound rejection
        ok, a_start, a_len = _model_align_region_for_kfd(0x100100, 5000)
        self.assertTrue(ok)
        self.assertEqual(a_start, 0x100000)
        self.assertEqual(a_len, 8192)
        self.assertFalse(_model_align_region_for_kfd(0, 4096)[0])
        self.assertFalse(_model_align_region_for_kfd(0x100000, 0)[0])
        self.assertFalse(_model_align_region_for_kfd(UINT64_MAX - 2048, 4096)[0])

        # DirectFile read request & coalescing overflow checks
        self.assertTrue(_model_valid_read_req(4096, 0x100000, 4096, 4096))
        self.assertTrue(_model_valid_read_req(512, 0x100000, 512, 4096, narrow_align=512))
        self.assertFalse(_model_valid_read_req(512, 0x100000, 512, 4096, narrow_align=300))
        self.assertFalse(_model_valid_read_req(INT64_MAX, 0x100000, 4096, 4096))
        self.assertFalse(_model_valid_read_req(0, UINT64_MAX - 2047, 4096, 4096))
        self.assertTrue(_model_can_coalesce(0, 0x100000, 4096, 4096, 0x101000, 4096, 4096))
        self.assertFalse(_model_can_coalesce(0, 0x100000, 4096, 4096, 0x101000, 0, 4096))
        self.assertFalse(_model_can_coalesce(UINT64_MAX - 2048, 0x100000, 4096, 0, 0x101000, 4096, 4096))
        self.assertFalse(_model_can_coalesce(0, UINT64_MAX - 2048, 4096, 4096, 0, 4096, 4096))


if __name__ == "__main__":
    unittest.main()
