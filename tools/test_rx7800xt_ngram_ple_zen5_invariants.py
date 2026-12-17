#!/usr/bin/env python3
"""Invariants for R60 Stream 6: N-gram / PLE / Zen 5 AVX-512 table-lookup
cold-load speed, 0-SSD safety, overflow hardening, and clean resource release."""

from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]

PLE_READER_CPP = ROOT / "engine" / "src" / "ngram" / "ple_reader.cpp"
ZEN5_TABLE_HPP = ROOT / "engine" / "src" / "ngram" / "zen5_avx512_table_lookup.hpp"
HY4_ENGRAM_CPP = ROOT / "engine" / "src" / "ngram" / "hy4_engram_reader.cpp"

OWNED_FILES = (
    PLE_READER_CPP,
    ZEN5_TABLE_HPP,
    HY4_ENGRAM_CPP,
)


def _read(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8")


class NgramEnvHygieneTests(unittest.TestCase):
    """Verify no static-latched getenv, no raw atoi/atoll, and ERANGE-safe parsing."""

    def test_no_raw_atoi_or_atoll(self) -> None:
        bad_re = re.compile(r"\b(?:std::)?(?:atoi|atoll|atol)\s*\(")
        for path in OWNED_FILES:
            src = _read(path)
            self.assertIsNone(
                bad_re.search(src),
                f"raw atoi/atol/atoll found in {path.relative_to(ROOT)}",
            )

    def test_no_static_latched_getenv(self) -> None:
        latch_re = re.compile(
            r"\bstatic\s+(?:const\s+)?(?:bool|int|size_t|uint\d+_t|int\d+_t|char\s*\*|auto)\s+\w+\s*=\s*[^;\n]*getenv\s*\("
        )
        for path in OWNED_FILES:
            src = _read(path)
            self.assertIsNone(
                latch_re.search(src),
                f"static-latched getenv() found in {path.relative_to(ROOT)}",
            )

    def test_strict_env_flag_and_erange_parsing(self) -> None:
        hy4 = _read(HY4_ENGRAM_CPP)
        self.assertIn("inline bool env_flag_eq1(const char* name) noexcept", hy4)
        self.assertIn("v != nullptr && v[0] == '1' && v[1] == '\\0'", hy4)

        ple = _read(PLE_READER_CPP)
        self.assertIn("inline bool env_flag_eq1(const char* name) noexcept", ple)
        self.assertIn("std::strtoll", ple)
        self.assertIn("errno == ERANGE", ple)

        z5 = _read(ZEN5_TABLE_HPP)
        self.assertIn("std::strtoull", z5)
        self.assertIn("errno = 0;", z5)
        self.assertIn("errno != 0", z5)


class Hy4EngramReaderHardeningTests(unittest.TestCase):
    """Verify hy4_engram_reader.cpp overflow, null, 0-SSD, and memory-release guards."""

    def test_pread_and_madvise_overflow_guards(self) -> None:
        src = _read(HY4_ENGRAM_CPP)
        self.assertIn("if (len == 0u) return true;", src)
        self.assertIn("if (fd < 0 || dst == nullptr) return false;", src)
        self.assertIn("static_cast<uint64_t>((std::numeric_limits<off_t>::max)())", src)
        self.assertIn("if (off > kMaxOff || static_cast<uint64_t>(len) > kMaxOff - off) return false;", src)
        self.assertIn("bytes > (std::numeric_limits<uintptr_t>::max)() - addr", src)

    def test_close_and_oom_cleanup_release_memory(self) -> None:
        src = _read(HY4_ENGRAM_CPP)
        self.assertIn("seed_index_.shrink_to_fit();", src)
        self.assertIn("seed_rows_.shrink_to_fit();", src)
        self.assertIn("lru_keys_.shrink_to_fit();", src)
        self.assertIn("lru_ref_.shrink_to_fit();", src)
        self.assertIn("lru_data_.shrink_to_fit();", src)
        self.assertIn("std::unordered_map<uint64_t, uint32_t>().swap(lru_map_);", src)
        self.assertIn("catch (const std::bad_alloc&)", src)
        self.assertIn("struct MissScratchGuard", src)

    def test_lookup_null_overflow_and_strict_zero_ssd_guards(self) -> None:
        src = _read(HY4_ENGRAM_CPP)
        self.assertIn("if (static_cast<size_t>(base->slot) > seed_rows.size() / HY4_ENGRAM_ROW_BYTES) return nullptr;", src)
        self.assertIn("if (out_raw == nullptr) return false;", src)
        self.assertIn("if (raw == nullptr || dst96 == nullptr) return;", src)
        self.assertIn(
            "if (n > (std::numeric_limits<size_t>::max)() / (static_cast<size_t>(HY4_ENGRAM_ROW_DIM) * sizeof(float)))",
            src,
        )
        self.assertIn('if (env_flag_eq1("STRATA_STRICT_ZERO_SSD"))', src)
        self.assertIn("if (fd < 0)", src)
        self.assertIn("if (!sorted)", src)


class Zen5TableLookupHardeningTests(unittest.TestCase):
    """Verify zen5_avx512_table_lookup.hpp stride, overflow, tail, and allocator guards."""

    def test_min_row_bytes_and_overflow_guards(self) -> None:
        src = _read(ZEN5_TABLE_HPP)
        self.assertIn("inline constexpr uint64_t min_row_bytes_for_format(TableFormat fmt, uint32_t dim) noexcept", src)
        self.assertGreaterEqual(src.count("const uint32_t vec_end = dim & ~15u;"), 4)
        self.assertIn("if (ptr == nullptr || row_bytes == 0u) return;", src)
        self.assertIn("for (size_t off = 0; off < rb; off += 64u)", src)
        self.assertIn("if (static_cast<size_t>(dim) > (std::numeric_limits<size_t>::max)() / sizeof(float)) return;", src)
        self.assertIn("static_cast<uint64_t>(rb) < min_rb", src)
        self.assertIn("table_rows > static_cast<uint64_t>((std::numeric_limits<size_t>::max)() / static_cast<size_t>(rb))", src)

    def test_allocator_and_ring_cleanup(self) -> None:
        src = _read(ZEN5_TABLE_HPP)
        self.assertIn("const bool can_round = try_large_pages && (bytes <= (std::numeric_limits<size_t>::max)() - (kAlign - 1u));", src)
        self.assertIn("ops_ = {};", src)


class PleReaderHardeningTests(unittest.TestCase):
    """Verify ple_reader.cpp cold-load pipelining, overflow guards, and clean close/open."""

    def test_cold_load_pipelining_and_bounds_guards(self) -> None:
        src = _read(PLE_READER_CPP)
        self.assertIn("if (p == nullptr || rb == 0u) return;", src)
        self.assertIn("for (size_t off = 0; off < nbytes; off += 64u)", src)
        self.assertIn("if (can_round && posix_memalign(&p, kHugeAlign, rounded) == 0 && p != nullptr)", src)
        self.assertIn("const uint64_t next_at = offset + next_done;", src)
        self.assertIn("POSIX_FADV_WILLNEED", src)
        self.assertIn("POSIX_FADV_DONTNEED", src)
        self.assertIn("if (rows == nullptr || src == nullptr) return;", src)
        self.assertIn("if (m.row_bytes == 0 || n > (std::numeric_limits<size_t>::max)() / m.row_bytes)", src)

    def test_open_guard_close_drain_and_shrink_to_fit(self) -> None:
        src = _read(PLE_READER_CPP)
        self.assertIn("struct OpenGuard", src)
        self.assertGreaterEqual(src.count("open_guard.committed = true;"), 3)
        self.assertIn("if (n <= 0) break;", src)
        self.assertIn("if (slot < m.inflight.size()) m.release_cells(slot, m.inflight[slot].io_cells);", src)
        self.assertIn("m.tickets.shrink_to_fit();", src)
        self.assertIn("m.delayed.shrink_to_fit();", src)
        self.assertIn("m.inflight.shrink_to_fit();", src)
        self.assertIn("m.free_slots.shrink_to_fit();", src)
        self.assertIn("static_cast<uint64_t>(j.inline_use.in_page) + row_bytes > c.bytes", src)
        self.assertIn("if (got == nullptr || n <= 0) return refill();", src)


class Zen5RuntimeBehaviorAndSyntaxTests(unittest.TestCase):
    """Compile-check owned C++20 sources and run bit-exact Zen 5 table-lookup checks."""

    def test_cpp20_syntax_and_zen5_runtime_parity(self) -> None:
        gxx = shutil.which("g++")
        if gxx is None:
            self.skipTest("g++ not available")

        # 1. Syntax-only check with -Wall -Wextra on both .cpp files
        res = subprocess.run(
            [
                gxx,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                f"-I{ROOT / 'engine' / 'include'}",
                f"-I{ROOT / 'engine' / 'src'}",
                "-fsyntax-only",
                str(HY4_ENGRAM_CPP),
                str(PLE_READER_CPP),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"g++ syntax check failed:\n{res.stderr}")
        self.assertEqual(res.stderr.strip(), "", f"unexpected compiler warnings:\n{res.stderr}")

        # 2. Compile and execute bit-exact + guard runtime harness for zen5_avx512_table_lookup.hpp
        harness = r"""
#include "ngram/zen5_avx512_table_lookup.hpp"
#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

using namespace strata::ngram::zen5;

int main() {
    // Verify min_row_bytes_for_format across all 8 formats
    assert(min_row_bytes_for_format(TableFormat::IQ4_NL, 160u) == 90u);
    assert(min_row_bytes_for_format(TableFormat::Q4_0, 160u) == 90u);
    assert(min_row_bytes_for_format(TableFormat::Q5_0, 160u) == 110u);
    assert(min_row_bytes_for_format(TableFormat::Q5_1, 160u) == 120u);
    assert(min_row_bytes_for_format(TableFormat::Q8_0, 160u) == 170u);
    assert(min_row_bytes_for_format(TableFormat::F8_E4M3, 160u) == 160u);
    assert(min_row_bytes_for_format(TableFormat::ENGRAM_I8_F32, 96u) == 100u);
    assert(min_row_bytes_for_format(TableFormat::BF16, 160u) == 320u);

    // Guard: short row_bytes (< min_row_bytes_for_format) must zero-fill safely without OOB read
    uint8_t tiny[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    uint32_t ids[2] = {0u, 1u};
    std::vector<float> out(2u * 160u, 42.0f);
    TableDesc bad_stride{};
    bad_stride.base = tiny;
    bad_stride.n_rows = 2u;
    bad_stride.row_dim = 160u;
    bad_stride.row_bytes = 4u;  // too small for IQ4_NL(160) == 90
    bad_stride.format = TableFormat::IQ4_NL;
    gather_dequant_ram_table(bad_stride, ids, 2u, out.data(), false, 4u);
    for (float v : out) assert(v == 0.0f);

    // Guard: zero-count and null pointers are no-ops
    gather_dequant_ram_table(bad_stride, static_cast<const uint32_t*>(nullptr), 0u, out.data());
    gather_dequant_ram_table(bad_stride, ids, 2u, static_cast<float*>(nullptr));
    prefetch_row_t0(nullptr, 128u);
    prefetch_row_t0(tiny, 0u);

    // Bit-exact 0-ULP parity across FP8 E4M3FN all 256 byte patterns + OOB row
    alignas(64) uint8_t fp8_tbl[256];
    for (uint32_t i = 0; i < 256u; ++i) fp8_tbl[i] = static_cast<uint8_t>(i);
    TableDesc fp8_desc{};
    fp8_desc.base = fp8_tbl;
    fp8_desc.n_rows = 8u;
    fp8_desc.row_dim = 32u;
    fp8_desc.row_bytes = 32u;
    fp8_desc.format = TableFormat::F8_E4M3;
    fp8_desc.table_scale = 0.75f;
    std::vector<uint32_t> fp8_ids = {0, 1, 2, 3, 4, 5, 6, 7, 99};
    std::vector<float> ref(fp8_ids.size() * 32u, -1.0f), got(fp8_ids.size() * 32u, -2.0f);
    gather_dequant_ram_table(fp8_desc, fp8_ids.data(), fp8_ids.size(), ref.data(), true, 4u);
    gather_dequant_ram_table(fp8_desc, fp8_ids.data(), fp8_ids.size(), got.data(), false, 4u);
    const ParityResult pr = compare_bit_exact(ref.data(), got.data(), ref.size());
    assert(pr.bit_exact && pr.max_ulp_diff == 0u);

    // LargePageTableBuffer: non-hugepage small allocation does not over-allocate 2 MiB
    LargePageTableBuffer buf;
    assert(buf.allocate(4096u, false));
    assert(buf.size_bytes() == 4096u);
    assert(buf.alloc_bytes() == 4096u);
    buf.release();
    assert(buf.data() == nullptr && buf.size_bytes() == 0u);

    // PinnedCpDmaRing init/destroy lifecycle
    PinnedCpDmaRing<2> ring;
    assert(ring.init(fp8_ids.size() * 32u));
    assert(ring.gather_dequant_and_upload_async(fp8_desc, fp8_ids.data(), fp8_ids.size(), nullptr, nullptr));
    ring.destroy();
    assert(ring.capacity_floats() == 0u);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            src_path = pathlib.Path(td) / "zen5_test.cpp"
            bin_path = pathlib.Path(td) / "zen5_test"
            src_path.write_text(harness, encoding="utf-8")
            comp = subprocess.run(
                [
                    gxx,
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    f"-I{ROOT / 'engine' / 'src'}",
                    str(src_path),
                    "-o",
                    str(bin_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(comp.returncode, 0, f"harness compile failed:\n{comp.stderr}")
            self.assertEqual(comp.stderr.strip(), "", f"harness compiler warnings:\n{comp.stderr}")
            run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, f"harness execution failed:\n{run.stderr}")


if __name__ == "__main__":
    unittest.main()
