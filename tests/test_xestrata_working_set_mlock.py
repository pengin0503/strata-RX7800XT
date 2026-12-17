"""Pytest harness for XeStrata's ported working-set & dynamic host range mlock headers.

Compiles and executes a C++17 ASan/UBSan test binary against:
  - engine/include/strata/platform/working_set.hpp
  - engine/include/strata/core/host_range_lock.hpp
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIR = REPO_ROOT / "engine" / "include"
WORKING_SET_HPP = INCLUDE_DIR / "strata" / "platform" / "working_set.hpp"
HOST_RANGE_LOCK_HPP = INCLUDE_DIR / "strata" / "core" / "host_range_lock.hpp"

CPP_TEST_SOURCE = r"""
#include "strata/platform/memory.hpp"
#include "strata/platform/working_set.hpp"
#include "strata/core/host_range_lock.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <vector>

namespace {

int g_checks = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL [%d]: %s\n", g_checks, what);
        std::exit(1);
    }
}

struct MockOsLockState {
    // Byte-granularity lock map: tracks exact locked byte count per address for overlap verification.
    std::map<uintptr_t, size_t> locked_segments;
    size_t total_locked = 0;
    size_t max_per_call = (std::numeric_limits<size_t>::max)();
    bool force_fail = false;
    uint64_t lock_calls = 0;
    uint64_t unlock_calls = 0;

    void reset() {
        locked_segments.clear();
        total_locked = 0;
        max_per_call = (std::numeric_limits<size_t>::max)();
        force_fail = false;
        lock_calls = 0;
        unlock_calls = 0;
    }

    size_t do_lock(const void* p, size_t n) {
        ++lock_calls;
        if (force_fail || p == nullptr || n == 0) return 0;
        const size_t got = (n < max_per_call) ? n : max_per_call;
        if (got == 0) return 0;
        const uintptr_t s = reinterpret_cast<uintptr_t>(p);
        const uintptr_t e = s + got;
        // Verify no OS-level double-lock overlap.
        for (const auto& kv : locked_segments) {
            const uintptr_t ks = kv.first;
            const uintptr_t ke = ks + kv.second;
            check(e <= ks || s >= ke, "mock OS must never receive overlapping lock calls");
        }
        locked_segments.emplace(s, got);
        total_locked += got;
        return got;
    }

    void do_unlock(const void* p, size_t n) {
        ++unlock_calls;
        check(p != nullptr && n > 0, "mock OS unlock receives non-null positive range");
        const uintptr_t s = reinterpret_cast<uintptr_t>(p);
        const uintptr_t e = s + n;
        // Find segment covering [s, e) (supports exact match or split subrange).
        auto it = locked_segments.upper_bound(s);
        check(it != locked_segments.begin(), "mock OS unlock range must be locked");
        --it;
        const uintptr_t ks = it->first;
        const uintptr_t ke = ks + it->second;
        check(ks <= s && e <= ke, "mock OS unlock range must lie within a locked segment");
        locked_segments.erase(it);
        if (ks < s) locked_segments.emplace(ks, static_cast<size_t>(s - ks));
        if (e < ke) locked_segments.emplace(e, static_cast<size_t>(ke - e));
        check(total_locked >= n, "mock OS total_locked does not underflow");
        total_locked -= n;
    }
};

MockOsLockState* g_mock = nullptr;

size_t mock_lock_fn(const void* p, size_t n) {
    return g_mock->do_lock(p, n);
}

void mock_unlock_fn(const void* p, size_t n) {
    g_mock->do_unlock(p, n);
}

const strata::core::HostRangeLock kMockHooks = {mock_lock_fn, mock_unlock_fn};

void test_working_set_ledger() {
    using strata::platform::WorkingSetLedger;
    constexpr uint64_t MiB = 1ull << 20;
    constexpr uint64_t base = 64 * MiB;

    WorkingSetLedger l(base);
    check(l.base() == base && l.minimum() == base && l.held() == 0, "initial ledger state");
    check(l.hold(100 * MiB), "first hold raises minimum");
    check(l.held() == 100 * MiB && l.minimum() == base + 100 * MiB + WorkingSetLedger::kSlack,
          "first hold adds 512 MiB slack");

    // Park/restore inside the 512 MiB slack band costs no OS quota call.
    check(!l.hold(200 * MiB), "hold within slack leaves minimum unchanged");
    check(!l.release(200 * MiB), "release within slack leaves minimum unchanged");
    check(l.held() == 100 * MiB && l.minimum() == base + 100 * MiB + WorkingSetLedger::kSlack,
          "slack band preserves held and minimum");

    const uint64_t prev = l.minimum();
    check(l.hold(2048 * MiB), "hold past slack raises minimum");
    check(l.minimum() == base + 2148 * MiB + WorkingSetLedger::kSlack,
          "raised minimum tracks held + slack");

    l.refused(prev);
    check(l.minimum() == prev, "refused restores previous minimum");
    check(l.hold(0) && l.minimum() == base + 2148 * MiB + WorkingSetLedger::kSlack,
          "subsequent hold retries after refusal");

    check(l.release(2048 * MiB), "large release lowers minimum once excess exceeds two slack");
    check(l.held() == 100 * MiB && l.minimum() == base + 100 * MiB + WorkingSetLedger::kSlack,
          "lowered minimum keeps one slack");

    check(l.release(500 * MiB), "releasing past held clamps to zero and restores base");
    check(l.held() == 0 && l.minimum() == base, "full release restores base minimum");
    check(!l.release(1), "release at zero is a no-op");

    WorkingSetLedger sat(base);
    check(sat.hold((std::numeric_limits<uint64_t>::max)()), "saturating hold does not wrap");
    check(sat.minimum() == (std::numeric_limits<uint64_t>::max)(), "saturating minimum caps at max");
}

void test_default_off_behavior() {
    MockOsLockState mock;
    g_mock = &mock;

    std::vector<uint8_t> buf(16384, 0x5A);
    strata::core::DynamicHostRangeLocker locker;
    check(!locker.enabled(), "DynamicHostRangeLocker defaults to OFF");

    locker.set_lock_hooks(&kMockHooks);
    locker.set_budget_cap(1 << 20);
    check(!locker.enabled(), "configuring hooks/cap keeps locker OFF until opted in");

    const size_t got = locker.lock_range(buf.data(), buf.size());
    check(got == 0, "default-OFF lock_range returns 0");
    check(locker.locked_bytes() == 0, "default-OFF locked_bytes stays 0");
    check(mock.lock_calls == 0 && mock.unlock_calls == 0, "default-OFF makes zero OS calls");

    // Opt in, lock, then disable -> must immediately unlock everything.
    locker.set_enabled(true);
    check(locker.enabled(), "set_enabled(true) opts in");
    check(locker.lock_range(buf.data(), 4096) == 4096, "opted-in lock succeeds");
    check(locker.locked_bytes() == 4096 && mock.total_locked == 4096, "opted-in accounting matches");

    locker.set_enabled(false);
    check(!locker.enabled(), "set_enabled(false) disables locker");
    check(locker.locked_bytes() == 0 && mock.total_locked == 0,
          "disabling immediately unlocks all ranges");
    check(locker.lock_range(buf.data(), 4096) == 0, "re-locked while disabled returns 0");

    g_mock = nullptr;
}

void test_budget_caps_and_dynamic_cap() {
    MockOsLockState mock;
    g_mock = &mock;

    std::vector<uint8_t> buf_a(8192, 1);
    std::vector<uint8_t> buf_b(8192, 2);
    std::vector<uint8_t> buf_c(8192, 3);

    size_t dynamic_cap = 4096;
    {
        strata::core::DynamicHostRangeLocker locker;
        locker.set_lock_hooks(&kMockHooks);
        locker.set_cap_provider([&]() -> size_t { return dynamic_cap; });
        locker.set_enabled(true);

        // Tight cap: 8 KiB requested, only 4 KiB locked.
        check(locker.lock_range(buf_a.data(), buf_a.size()) == 4096,
              "tight dynamic cap clamps first lock to 4 KiB");
        check(locker.locked_bytes() == 4096 && mock.total_locked == 4096,
              "accounting matches tight dynamic cap");

        // Cap saturated: additional range gets 0.
        check(locker.lock_range(buf_b.data(), buf_b.size()) == 0,
              "saturated cap refuses additional lock cleanly");
        check(locker.locked_bytes() == 4096, "locked_bytes unchanged when cap saturated");

        // Cap relaxes to 10 KiB: buf_b gets 6 KiB (4 + 6 = 10 KiB).
        dynamic_cap = 10240;
        check(locker.lock_range(buf_b.data(), buf_b.size()) == 6144,
              "relaxed cap allows remaining 6 KiB");
        check(locker.locked_bytes() == 10240 && mock.total_locked == 10240,
              "total locked hits exact 10 KiB cap");

        // Cap shrinks below currently locked bytes: new locks return 0, existing stay intact.
        dynamic_cap = 2048;
        check(locker.lock_range(buf_c.data(), buf_c.size()) == 0,
              "shrunk cap blocks new locks without corrupting existing");
        check(locker.locked_bytes() == 10240 && mock.total_locked == 10240,
              "existing locks preserved when cap shrinks");

        // Unlock buf_a -> releases 4 KiB.
        check(locker.unlock_range(buf_a.data(), buf_a.size()) == 4096,
              "unlock_range releases buf_a exact locked prefix");
        check(locker.locked_bytes() == 6144 && mock.total_locked == 6144,
              "locked_bytes reflects buf_b only");
    }
    // Destructor must release remaining buf_b cleanly.
    check(mock.total_locked == 0 && mock.locked_segments.empty(),
          "destructor unlocks remaining ranges cleanly");

    // Verify compute_conversation_lock_cap parity with XeStrata.
    constexpr uint64_t GiB = 1ull << 30;
    {
        strata::core::HostMemorySnapshot unknown{};
        unknown.valid = false;
        check(strata::core::compute_conversation_lock_cap(8 * GiB, 0, 2 * GiB, unknown) == 8 * GiB,
              "unknown telemetry falls back to tier budget");
        check(strata::core::compute_conversation_lock_cap(0, 0, 2 * GiB, unknown) == 0,
              "zero budget yields zero cap");

        strata::core::HostMemorySnapshot mem{};
        mem.valid = true;
        mem.available = 10 * GiB;
        mem.mem_available = 10 * GiB;
        mem.cma_free = 2 * GiB;  // host_pinnable = 8 GiB
        // floor = max(3 GiB, 2.5 GiB) = 3 GiB; spare = 8 - 3 = 5 GiB; already = 1 GiB -> cap = 6 GiB.
        const size_t cap = strata::core::compute_conversation_lock_cap(
            12 * GiB, 1 * GiB, 3 * GiB, mem, uint64_t(2560) << 20);
        check(cap == 6 * GiB, "CMA subtraction and reserve floor compute exact 6 GiB cap");

        // Tight memory below reserve floor: spare = 0 -> cap = already_locked.
        mem.available = 1 * GiB;
        mem.mem_available = 1 * GiB;
        mem.cma_free = 0;
        const size_t tight_cap = strata::core::compute_conversation_lock_cap(
            12 * GiB, 2 * GiB, 3 * GiB, mem, uint64_t(2560) << 20);
        check(tight_cap == 2 * GiB, "below-reserve host memory caps at already_locked");
    }

    g_mock = nullptr;
}

void test_overlapping_and_adjacent_ranges() {
    MockOsLockState mock;
    g_mock = &mock;

    std::vector<uint8_t> arena(32768, 0xAB);
    uint8_t* base = arena.data();

    strata::core::DynamicHostRangeLocker locker;
    locker.set_lock_hooks(&kMockHooks);
    locker.set_budget_cap(32768);
    locker.set_enabled(true);

    // 1. Adjacent ranges: [0, 4096) and [4096, 8192).
    check(locker.lock_range(base + 0, 4096) == 4096, "adjacent range 1 locks");
    check(locker.lock_range(base + 4096, 4096) == 4096, "adjacent range 2 locks");
    check(locker.locked_bytes() == 8192 && mock.total_locked == 8192,
          "adjacent ranges sum to 8 KiB");
    check(locker.unlock_range(base + 0, 4096) == 4096, "unlocking adjacent 1 releases 4 KiB");
    check(locker.locked_bytes() == 4096 && mock.total_locked == 4096,
          "adjacent 2 remains locked after adjacent 1 unlocked");
    check(locker.unlock_range(base + 4096, 4096) == 4096, "unlocking adjacent 2 releases 4 KiB");
    check(locker.locked_bytes() == 0 && mock.total_locked == 0, "all adjacent ranges unlocked");

    // 2. Exact duplicate range: [0, 4096) locked twice.
    const uint64_t calls_before_dup = mock.lock_calls;
    check(locker.lock_range(base + 0, 4096) == 4096, "duplicate first lock");
    check(locker.lock_range(base + 0, 4096) == 4096, "duplicate second lock reuses segment");
    check(mock.lock_calls == calls_before_dup + 1, "duplicate lock makes no redundant OS call");
    check(locker.locked_bytes() == 4096 && mock.total_locked == 4096,
          "duplicate lock does not double-count bytes");
    check(locker.unlock_range(base + 0, 4096) == 0,
          "first unlock of duplicate decrements refcount without OS unlock");
    check(locker.locked_bytes() == 4096 && mock.total_locked == 4096,
          "duplicate stays locked until last holder unlocks");
    check(locker.unlock_range(base + 0, 4096) == 4096,
          "second unlock of duplicate performs OS unlock");
    check(locker.locked_bytes() == 0 && mock.total_locked == 0, "duplicate fully released");

    // 3. Partial overlap: A=[0, 8192), B=[4096, 12288), C=[2048, 6144) (interior subrange).
    check(locker.lock_range(base + 0, 8192) == 8192, "overlap A=[0,8K)");
    check(locker.lock_range(base + 4096, 8192) == 8192, "overlap B=[4K,12K)");
    check(locker.locked_bytes() == 12288 && mock.total_locked == 12288,
          "A union B is exactly 12 KiB");
    check(locker.lock_range(base + 2048, 4096) == 4096, "overlap C=[2K,6K) interior subrange");
    check(locker.locked_bytes() == 12288 && mock.total_locked == 12288,
          "interior subrange adds 0 bytes");

    // Unlock A=[0, 8K): only [0, 2K) has refcount==1; [2K, 8K) still held by C and/or B.
    check(locker.unlock_range(base + 0, 8192) == 2048,
          "unlocking A releases only exclusive [0,2K) prefix");
    check(locker.locked_bytes() == 10240 && mock.total_locked == 10240,
          "remaining union C union B is 10 KiB");

    // Unlock C=[2K, 6K): [2K, 4K) becomes 0; [4K, 6K) still held by B.
    check(locker.unlock_range(base + 2048, 4096) == 2048,
          "unlocking C releases only exclusive [2K,4K)");
    check(locker.locked_bytes() == 8192 && mock.total_locked == 8192,
          "remaining B=[4K,12K) is 8 KiB");

    // Unlock B=[4K, 12K): releases all remaining 8 KiB.
    check(locker.unlock_range(base + 4096, 8192) == 8192, "unlocking B releases 8 KiB");
    check(locker.locked_bytes() == 0 && mock.total_locked == 0 && locker.active_segments() == 0,
          "all overlapping ranges cleanly released to zero");

    // 4. Budget-capped partial lease followed by tail lease after cap increase.
    size_t cap = 4096;
    locker.set_cap_provider([&]() -> size_t { return cap; });
    check(locker.lock_range(base + 0, 8192) == 4096, "partial lease A covers [0,4K)");
    cap = 16384;
    check(locker.lock_range(base + 4096, 4096) == 4096, "tail lease B covers [4K,8K)");
    check(locker.locked_bytes() == 8192, "A + B cover 8 KiB");
    // Unlocking A with its requested 8192 must ONLY release [0,4K), NOT B's [4K,8K)!
    check(locker.unlock_range(base + 0, 8192) == 4096,
          "unlocking partial lease A does not disturb tail lease B");
    check(locker.locked_bytes() == 4096 && mock.total_locked == 4096,
          "tail lease B remains intact at 4 KiB");
    check(locker.unlock_range(base + 4096, 4096) == 4096, "tail lease B unlocks cleanly");
    check(locker.locked_bytes() == 0 && mock.total_locked == 0, "zero bytes remain locked");

    g_mock = nullptr;
}

void test_failure_handling_and_real_os_mlock() {
    MockOsLockState mock;
    g_mock = &mock;

    std::vector<uint8_t> buf(8192, 0xCC);
    strata::core::DynamicHostRangeLocker locker;
    locker.set_lock_hooks(&kMockHooks);
    locker.set_budget_cap(65536);
    locker.set_enabled(true);

    // Simulated ENOMEM/EPERM total refusal.
    mock.force_fail = true;
    check(locker.lock_range(buf.data(), buf.size()) == 0, "simulated refusal returns 0");
    check(locker.locked_bytes() == 0 && mock.total_locked == 0, "refusal leaves 0 locked bytes");
    check(locker.stats().refusals == 1, "refusal counter incremented");

    // Simulated partial OS grant (2 KiB out of 8 KiB).
    mock.force_fail = false;
    mock.max_per_call = 2048;
    check(locker.lock_range(buf.data(), buf.size()) == 2048, "partial OS grant returns 2 KiB");
    check(locker.locked_bytes() == 2048 && mock.total_locked == 2048,
          "partial grant accounted accurately");
    check(locker.stats().partial_locks == 1, "partial_locks counter incremented");
    check(locker.unlock_range(buf.data(), 2048) == 2048, "partial grant unlocks exact 2 KiB");
    check(locker.locked_bytes() == 0 && mock.total_locked == 0, "post-partial unlock is clean");

    // Null / zero edge cases.
    check(locker.lock_range(nullptr, 4096) == 0, "null pointer lock returns 0");
    check(locker.lock_range(buf.data(), 0) == 0, "zero-byte lock returns 0");
    check(locker.unlock_range(nullptr, 4096) == 0, "null pointer unlock returns 0");
    check(locker.unlock_range(buf.data(), 4096) == 0, "unlocking unknown range returns 0");

    g_mock = nullptr;

    // Real OS platform layer tests (Linux mlock/munlock + RLIMIT_MEMLOCK).
    const uint64_t ps = strata::platform::os_page_size();
    check(ps >= 4096 && (ps & (ps - 1)) == 0, "os_page_size is a power-of-two >= 4096");

    const auto lim = strata::platform::query_memlock_limit();
#if !defined(_WIN32)
    check(lim.valid, "RLIMIT_MEMLOCK query succeeds on Linux/POSIX");
#endif

    // Null / zero platform calls never crash.
    const auto null_out = strata::platform::lock_pages_resident(nullptr, ps);
    check(!null_out.ok && null_out.locked_bytes == 0, "platform null lock returns !ok");
    const auto zero_out = strata::platform::lock_pages_resident(buf.data(), 0);
    check(!zero_out.ok && zero_out.locked_bytes == 0, "platform zero lock returns !ok");

    // Attempt real mlock on a small 2-page buffer via DynamicHostRangeLocker::enable_default_lock.
    std::vector<uint8_t> real_buf(static_cast<size_t>(ps * 2), 0x42);
    strata::core::DynamicHostRangeLocker os_locker;
    os_locker.enable_default_lock(static_cast<size_t>(ps * 4));
    check(os_locker.enabled(), "enable_default_lock enables locker");

    const size_t real_got = os_locker.lock_range(real_buf.data(), real_buf.size());
    // In restricted containers RLIMIT_MEMLOCK may be 0 (ENOMEM/EPERM) -> must degrade gracefully
    // without crashing; when permitted, real_got == real_buf.size().
    check(real_got == 0 || real_got == real_buf.size(),
          "real OS mlock either locks cleanly or degrades gracefully on ENOMEM/EPERM");
    if (real_got > 0) {
        check(os_locker.locked_bytes() == real_got, "real OS locked_bytes tracked");
        check(os_locker.unlock_range(real_buf.data(), real_buf.size()) == real_got,
              "real OS unlock releases exact bytes");
    }
    os_locker.unlock_all();
    check(os_locker.locked_bytes() == 0, "real OS locker ends at 0 locked bytes");
}

}  // namespace

int main() {
    test_working_set_ledger();
    test_default_off_behavior();
    test_budget_caps_and_dynamic_cap();
    test_overlapping_and_adjacent_ranges();
    test_failure_handling_and_real_os_mlock();
    std::printf("ALL XESTRATA WORKING-SET & MLOCK TESTS PASSED (%d checks)\n", g_checks);
    return 0;
}
"""



def _compiler_supports_sanitizers(gpp: Optional[str]) -> bool:
    if not gpp:
        return False
    with tempfile.TemporaryDirectory() as tmpdir:
        ext = ".exe" if os.name == "nt" else ""
        binary = os.path.join(tmpdir, f"san_probe{ext}")
        proc = subprocess.run(
            [
                gpp,
                "-std=c++17",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                "-x",
                "c++",
                "-",
                "-o",
                binary,
            ],
            input="int main() { return 0; }\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            return False
        run = subprocess.run([binary], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        return run.returncode == 0


class TestXeStrataWorkingSetMlock(unittest.TestCase):
    gpp: str | None = None
    san_ok: bool = False
    results: dict[str, tuple[subprocess.CompletedProcess[str], subprocess.CompletedProcess[str] | None]] = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls.gpp = shutil.which("g++")
        cls.results = {}
        if not cls.gpp:
            return
        cls.san_ok = _compiler_supports_sanitizers(cls.gpp)
        variants: list[tuple[str, list[str]]] = [("release_O2_Werror", [])]
        if cls.san_ok:
            variants.append(("asan_ubsan", ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]))

        def _build_and_run(label: str, extra_flags: list[str]) -> tuple[subprocess.CompletedProcess[str], subprocess.CompletedProcess[str] | None]:
            with tempfile.TemporaryDirectory() as tmpdir:
                ext = ".exe" if os.name == "nt" else ""
                src_path = Path(tmpdir) / f"test_xestrata_ws_mlock_{label}.cpp"
                bin_path = Path(tmpdir) / f"test_xestrata_ws_mlock_{label}{ext}"
                src_path.write_text(CPP_TEST_SOURCE, encoding="utf-8")
                opt_flag = "-O0" if any(f.startswith("-fsanitize=") for f in extra_flags) else "-O2"
                compile_cmd = [
                    cls.gpp,
                    "-std=c++17",
                    opt_flag,
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    *extra_flags,
                    f"-I{INCLUDE_DIR}",
                    str(src_path),
                    "-o",
                    str(bin_path),
                ]
                comp = subprocess.run(compile_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
                run = None
                if comp.returncode == 0 and not comp.stderr.strip():
                    run = subprocess.run([str(bin_path)], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
                return comp, run

        with ThreadPoolExecutor(max_workers=len(variants)) as pool:
            futs = {label: pool.submit(_build_and_run, label, flags) for label, flags in variants}
            for label, fut in futs.items():
                cls.results[label] = fut.result()

    def _assert_cpp_variant(self, label: str) -> str:
        if not self.gpp:
            self.skipTest("g++ not available on this host")
        comp, run = self.results[label]
        self.assertEqual(
            comp.returncode,
            0,
            f"[{label}] g++ compilation failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
        )
        self.assertEqual(
            comp.stderr.strip(),
            "",
            f"[{label}] Expected zero compiler warnings, got:\n{comp.stderr}",
        )
        self.assertIsNotNone(run)
        assert run is not None
        self.assertEqual(
            run.returncode,
            0,
            f"[{label}] C++ test binary failed (rc={run.returncode}):\n"
            f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("ALL XESTRATA WORKING-SET & MLOCK TESTS PASSED", run.stdout)
        return run.stdout

    def test_headers_exist_and_have_platform_guards(self) -> None:
        self.assertTrue(WORKING_SET_HPP.is_file(), f"Missing {WORKING_SET_HPP}")
        self.assertTrue(HOST_RANGE_LOCK_HPP.is_file(), f"Missing {HOST_RANGE_LOCK_HPP}")

        ws_text = WORKING_SET_HPP.read_text(encoding="utf-8")
        self.assertIn("#if defined(_WIN32)", ws_text)
        self.assertIn("SetProcessWorkingSetSizeEx", ws_text)
        self.assertIn("VirtualLock", ws_text)
        self.assertIn("RLIMIT_MEMLOCK", ws_text)
        self.assertIn("mlock", ws_text)
        self.assertIn("munlock", ws_text)

        hrl_text = HOST_RANGE_LOCK_HPP.read_text(encoding="utf-8")
        self.assertIn("struct HostRangeLock", hrl_text)
        self.assertIn("class DynamicHostRangeLocker", hrl_text)
        self.assertIn("bool enabled_ = false;", hrl_text)

    def test_cpp17_release_strict_werror(self) -> None:
        out = self._assert_cpp_variant("release_O2_Werror")
        self.assertIn("ALL XESTRATA WORKING-SET & MLOCK TESTS PASSED", out)

    def test_cpp17_asan_ubsan(self) -> None:
        if not self.gpp:
            self.skipTest("g++ not available on this host")
        if not self.san_ok:
            self.skipTest("ASan/UBSan not supported by host g++")
        out = self._assert_cpp_variant("asan_ubsan")
        self.assertIn("ALL XESTRATA WORKING-SET & MLOCK TESTS PASSED", out)


if __name__ == "__main__":
    unittest.main()
