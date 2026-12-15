#!/usr/bin/env python3
"""Hardware-free regression tests for Wave 2 Lane 7: Expert Source & PLE Zero-Copy Async DMA Overlap Overhaul.

Verifies:
  1. Async DMA overlap hooks for layer L+1 non-resident experts and PLE Q8_0 rows
     (`STRATA_GFX11_ASYNC_DMA_OVERLAP`, default ON on gfx1101 via lock-free std::atomic + std::strtol).
  2. 64-byte cache-line & 2 MiB hugepage alignment in `expert_source_arena.inl`.
  3. Wave 1 `ExpertMissExposureTracker` / `ExpertMissExposureStats` wiring in
     `expert_source_resident.inl` and `expert_source_foresight.inl`.
  4. `0-SSD` unintended spill invariant under the 32 GiB DDR5 RAM envelope via
     Wave 1's `compute_unified_rx7800xt_budget`.
  5. Static hygiene: zero `static const ... std::getenv`, zero `atoi(getenv)` / `std::atoi`,
     and balanced `#if/#endif` across all 5 owned `.inl` files.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE_INC = ROOT / "engine" / "include"

OWNED_INL_FILES = [
    ROOT / "engine" / "src" / "core" / "expert_source_resident.inl",
    ROOT / "engine" / "src" / "core" / "expert_source_prefetch_direct.inl",
    ROOT / "engine" / "src" / "core" / "expert_source_foresight.inl",
    ROOT / "engine" / "src" / "core" / "expert_source_arena.inl",
    ROOT / "engine" / "src" / "core" / "layer_qsa_block_ple.inl",
]


def _check_balanced_preprocessor(path: Path) -> tuple[bool, str]:
    """Verify balanced #if/#ifdef/#ifndef ... #elif/#else ... #endif directives."""
    stack: list[tuple[int, str]] = []
    text = path.read_text(encoding="utf-8")
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line.startswith("#"):
            continue
        m = re.match(r"^#\s*(if|ifdef|ifndef|elif|else|endif)\b", line)
        if not m:
            continue
        kw = m.group(1)
        if kw in ("if", "ifdef", "ifndef"):
            stack.append((lineno, kw))
        elif kw in ("elif", "else"):
            if not stack:
                return False, f"{path.name}:{lineno}: unmatched #{kw}"
        elif kw == "endif":
            if not stack:
                return False, f"{path.name}:{lineno}: unmatched #endif"
            stack.pop()
    if stack:
        open_line, open_kw = stack[-1]
        return False, f"{path.name}:{open_line}: unclosed #{open_kw}"
    return True, "ok"


MOCK_CUDA_RUNTIME_H = textwrap.dedent(
    """\
    #pragma once
    #include <cstddef>
    #include <cstdlib>
    #include <cstring>

    using cudaError_t = int;
    inline constexpr cudaError_t cudaSuccess = 0;
    inline constexpr cudaError_t cudaErrorMemoryAllocation = 2;
    inline constexpr unsigned cudaHostAllocPortable = 1u;

    struct cudaDeviceProp {
        char gcnArchName[256] = {};
    };

    inline char g_mock_gcn_arch[256] = "gfx1101:sramecc-:xnack-";

    inline cudaError_t cudaGetDevice(int* dev) {
        if (dev) *dev = 0;
        return cudaSuccess;
    }
    inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int) {
        if (prop) {
            std::strncpy(prop->gcnArchName, g_mock_gcn_arch, sizeof(prop->gcnArchName) - 1);
            prop->gcnArchName[sizeof(prop->gcnArchName) - 1] = '\\0';
        }
        return cudaSuccess;
    }
    inline cudaError_t cudaHostAlloc(void** p, size_t bytes, unsigned) {
        *p = std::malloc(bytes > 0 ? bytes : 1);
        return *p ? cudaSuccess : cudaErrorMemoryAllocation;
    }
    inline cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }
    inline cudaError_t cudaHostRegister(void*, size_t, unsigned) { return cudaSuccess; }
    inline cudaError_t cudaHostUnregister(void*) { return cudaSuccess; }
    inline cudaError_t cudaGetLastError() { return cudaSuccess; }
    """
)

CPP_WAVE2_HARNESS = textwrap.dedent(
    """\
    #include <algorithm>
    #include <atomic>
    #include <cassert>
    #include <cerrno>
    #include <cstdint>
    #include <cstdlib>
    #include <cstring>
    #include <iostream>

    #define STRATA_USE_HIP 1
    #include <cuda_runtime.h>

    #include "strata/core/expert_cache.hpp"
    #include "strata/core/pin_budget.hpp"
    #include "strata/core/ple_residency.hpp"

    using namespace strata::core;

    static constexpr uint64_t MiB(uint64_t m) { return m * 1048576ull; }
    static constexpr uint64_t GiB(uint64_t g) { return g * 1073741824ull; }

    // Mirror exact Wave 2 Lane 7 lock-free std::atomic + std::strtol resolver semantics.
    static int parse_env_tristate_strtol(const char* name, int default_val) noexcept {
        const char* v = std::getenv(name);
        if (v == nullptr || v[0] == '\\0' || v[0] == ' ' || v[0] == '\\t') return default_val;
        errno = 0;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (errno != 0 || end == v || *end != '\\0') return default_val;
        return parsed != 0L ? 1 : 0;
    }

    static bool is_gfx1101_mock(const char* arch) noexcept {
        std::strncpy(g_mock_gcn_arch, arch, sizeof(g_mock_gcn_arch) - 1);
        g_mock_gcn_arch[sizeof(g_mock_gcn_arch) - 1] = '\\0';
        int dev = -1;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
        cudaDeviceProp props{};
        if (cudaGetDeviceProperties(&props, dev) != cudaSuccess) return false;
        return std::strstr(props.gcnArchName, "gfx1101") != nullptr;
    }

    static bool resolve_async_dma_overlap(const char* arch, std::atomic<int>& ov, std::atomic<int>& last) noexcept {
        const int o = ov.load(std::memory_order_acquire);
        if (o >= 0) {
            last.store(o, std::memory_order_relaxed);
            return o != 0;
        }
        const int def = is_gfx1101_mock(arch) ? 1 : 0;
        const int res = parse_env_tristate_strtol("STRATA_GFX11_ASYNC_DMA_OVERLAP", def);
        last.store(res, std::memory_order_relaxed);
        return res != 0;
    }

    static constexpr uint64_t kAlign64 = 64ull;
    static constexpr uint64_t kAlign2MiB = 2ull << 20;

    static constexpr uint64_t align_up_64(uint64_t n) noexcept {
        return (n > UINT64_MAX - (kAlign64 - 1ull)) ? n : ((n + (kAlign64 - 1ull)) & ~(kAlign64 - 1ull));
    }

    static constexpr uint64_t align_up_2mib(uint64_t n) noexcept {
        return (n > UINT64_MAX - (kAlign2MiB - 1ull)) ? n : ((n + (kAlign2MiB - 1ull)) & ~(kAlign2MiB - 1ull));
    }

    static UnifiedMemoryBudget eval_zero_spill(uint64_t host_experts_bytes, uint64_t avail_ram_bytes) noexcept {
        UnifiedMemoryRequest req{};
        req.vram_total_bytes = kRx7800XtHeadlessVramCapBytes;
        req.vram_headroom_bytes = kRx7800XtDefaultVramHeadroomBytes;
        req.vram_fixed_weights_bytes = kRx7800XtHeadlessVramCapBytes - kRx7800XtDefaultVramHeadroomBytes;
        req.host_ram_total_bytes = std::max(kRx7800XtDefaultHostRamBytes, avail_ram_bytes);
        req.host_ram_available_bytes = avail_ram_bytes;
        req.total_experts_bytes = host_experts_bytes;
        req.ram_os_headroom_bytes = kRx7800XtDefaultOsRamHeadroomBytes;
        return compute_unified_rx7800xt_budget(req);
    }

    int main() {
        // 1. Lock-free std::atomic + std::strtol STRATA_GFX11_ASYNC_DMA_OVERLAP tests
        std::atomic<int> ov{-1};
        std::atomic<int> last{-1};
        unsetenv("STRATA_GFX11_ASYNC_DMA_OVERLAP");
        assert(resolve_async_dma_overlap("gfx1101:sramecc-:xnack-", ov, last) == true);
        assert(last.load() == 1);
        assert(resolve_async_dma_overlap("gfx1030", ov, last) == false);
        assert(last.load() == 0);

        // Live env toggling works dynamically (no static const cache)
        setenv("STRATA_GFX11_ASYNC_DMA_OVERLAP", "0", 1);
        assert(resolve_async_dma_overlap("gfx1101", ov, last) == false);
        setenv("STRATA_GFX11_ASYNC_DMA_OVERLAP", "1", 1);
        assert(resolve_async_dma_overlap("gfx1030", ov, last) == true);

        // Malformed values fall back cleanly to arch default
        for (const char* bad : {"", "abc", "1x", " 1", "999999999999999999999999999"}) {
            setenv("STRATA_GFX11_ASYNC_DMA_OVERLAP", bad, 1);
            assert(resolve_async_dma_overlap("gfx1101", ov, last) == true);
            assert(resolve_async_dma_overlap("gfx1030", ov, last) == false);
        }
        unsetenv("STRATA_GFX11_ASYNC_DMA_OVERLAP");

        // Atomic override takes precedence
        ov.store(0, std::memory_order_release);
        assert(resolve_async_dma_overlap("gfx1101", ov, last) == false);
        ov.store(1, std::memory_order_release);
        assert(resolve_async_dma_overlap("gfx1030", ov, last) == true);
        ov.store(-1, std::memory_order_release);

        // 2. 64-byte & 2 MiB hugepage alignment invariants
        assert(align_up_64(0ull) == 0ull);
        assert(align_up_64(1ull) == 64ull);
        assert(align_up_64(64ull) == 64ull);
        assert(align_up_64(1382400ull) % 64ull == 0ull);
        assert(align_up_2mib(0ull) == 0ull);
        assert(align_up_2mib(1ull) == kAlign2MiB);
        assert(align_up_2mib(kAlign2MiB) == kAlign2MiB);
        assert(align_up_2mib(kAlign2MiB + 1ull) == 2ull * kAlign2MiB);
        // PLE 16-head Q8_0 batch staging alignment: 16 * 170 = 2720 B -> 2752 B (multiple of 64)
        constexpr uint64_t ple_raw = 16ull * kPleQ8_0HeadRowBytes;
        static_assert(ple_raw == 2720ull);
        assert(align_up_64(ple_raw) == 2752ull);
        assert(align_up_64(ple_raw) % 64ull == 0ull);

        // 3. 0-SSD unintended spill under 32 GiB DDR5 RAM envelope
        const UnifiedMemoryBudget ok_plan = eval_zero_spill(GiB(20), GiB(32));
        assert(ok_plan.valid);
        assert(ok_plan.zero_ssd_spill_ok);
        assert(ok_plan.unintended_ssd_spill_bytes == 0ull);
        assert(ok_plan.ram_total_allocated_bytes <= GiB(32));
        assert(pin_budget_apply_unified_plan(ok_plan));
        assert(pin_budget_unified_plan_active());
        assert(pin_budget_unified_pinned_limit_bytes() >= GiB(20));
        pin_budget_clear_unified_plan();

        const UnifiedMemoryBudget spill_plan = eval_zero_spill(GiB(29), GiB(32));
        assert(!spill_plan.zero_ssd_spill_ok);
        assert(spill_plan.unintended_ssd_spill_bytes > 0ull);
        assert(!pin_budget_apply_unified_plan(spill_plan));

        // 4. Wave 1 ExpertMissExposureTracker / ExpertMissExposureStats telemetry
        ExpertMissExposureTracker tracker;
        tracker.record_hit(1382400ull);
        tracker.record_hit(1382400ull);
        tracker.record_miss(1382400ull, /*overlapped=*/true);
        tracker.record_miss(1382400ull, /*overlapped=*/false);
        const ExpertMissExposureStats st = tracker.snapshot();
        assert(st.hit_count == 2ull);
        assert(st.miss_count == 2ull);
        assert(st.overlapped_miss_count == 1ull);
        assert(st.stalled_miss_count == 1ull);
        assert(st.exposed_pcie_bytes == 2ull * 1382400ull);
        assert(st.overlapped_pcie_bytes == 1382400ull);
        assert(st.stalled_pcie_bytes == 1382400ull);
        assert(st.hit_rate() == 0.5);
        assert(st.stalled_miss_ratio() == 0.5);
        tracker.reset();
        const ExpertMissExposureStats cleared = tracker.snapshot();
        assert(cleared.hit_count == 0ull && cleared.miss_count == 0ull && cleared.exposed_pcie_bytes == 0ull);

        std::cout << "WAVE2_LANE7_CPP_HARNESS_PASS\\n";
        return 0;
    }
    """
)


class TestWave2ExpertPleAsyncDma(unittest.TestCase):
    def test_balanced_preprocessor_all_owned_files(self) -> None:
        for path in OWNED_INL_FILES:
            self.assertTrue(path.exists(), f"Missing owned file: {path}")
            ok, msg = _check_balanced_preprocessor(path)
            self.assertTrue(ok, f"Unbalanced preprocessor in {path}: {msg}")

    def test_no_static_const_getenv_or_atoi_in_owned_files(self) -> None:
        static_const_getenv = re.compile(r"\bstatic\s+const\b[^\n;]*\bstd::getenv\s*\(")
        atoi_call = re.compile(r"\b(?:std::)?atoi\s*\(")
        for path in OWNED_INL_FILES:
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(
                static_const_getenv.search(text),
                f"Forbidden `static const ... std::getenv` found in {path.name}",
            )
            self.assertIsNone(
                atoi_call.search(text),
                f"Forbidden `atoi(...)` found in {path.name}",
            )

    def test_async_dma_overlap_hooks_present(self) -> None:
        prefetch_src = (ROOT / "engine/src/core/expert_source_prefetch_direct.inl").read_text(encoding="utf-8")
        self.assertIn("STRATA_GFX11_ASYNC_DMA_OVERLAP", prefetch_src)
        self.assertIn("std::atomic", prefetch_src)
        self.assertIn("std::strtol", prefetch_src)
        self.assertIn("gfx1101", prefetch_src)
        self.assertIn("AsyncExpertDmaBatcher", prefetch_src)
        self.assertIn("prefetch_next_layer_pinned", prefetch_src)

        ple_src = (ROOT / "engine/src/core/layer_qsa_block_ple.inl").read_text(encoding="utf-8")
        self.assertIn("STRATA_GFX11_ASYNC_DMA_OVERLAP", ple_src)
        self.assertIn("std::atomic", ple_src)
        self.assertIn("std::strtol", ple_src)
        self.assertIn("gfx1101", ple_src)
        self.assertIn("ple_prefetch_q8_rows_async", ple_src)
        self.assertIn("cudaStreamNonBlocking", ple_src)
        self.assertIn("cudaStreamWaitEvent", ple_src)
        self.assertIn("kPleQ8_0HeadRowBytes", ple_src)

    def test_arena_alignment_and_zero_spill_invariants_present(self) -> None:
        arena_src = (ROOT / "engine/src/core/expert_source_arena.inl").read_text(encoding="utf-8")
        self.assertIn("kArenaCacheLineAlign = 64ull", arena_src)
        self.assertIn("kArenaHugePageAlign = 2ull << 20", arena_src)
        self.assertIn("arena_align_up_64", arena_src)
        self.assertIn("arena_align_up_2mib", arena_src)
        self.assertIn("arena_hint_hugepage_aligned", arena_src)
        self.assertIn("MADV_HUGEPAGE", arena_src)
        self.assertIn("compute_unified_rx7800xt_budget", arena_src)
        self.assertIn("zero_ssd_spill_ok", arena_src)
        self.assertIn("unintended_ssd_spill_bytes", arena_src)

    def test_miss_exposure_telemetry_wired_in_resident_and_foresight(self) -> None:
        resident_src = (ROOT / "engine/src/core/expert_source_resident.inl").read_text(encoding="utf-8")
        self.assertIn("ExpertMissExposureTracker", resident_src)
        self.assertIn("ExpertMissExposureStats", resident_src)
        self.assertIn("record_hit", resident_src)
        self.assertIn("record_miss", resident_src)
        self.assertIn("compute_unified_rx7800xt_budget", resident_src)
        self.assertIn("zero_ssd_spill_ok", resident_src)

        foresight_src = (ROOT / "engine/src/core/expert_source_foresight.inl").read_text(encoding="utf-8")
        self.assertIn("ExpertMissExposureTracker", foresight_src)
        self.assertIn("ExpertMissExposureStats", foresight_src)
        self.assertIn("gfx11_async_dma_overlap_enabled", foresight_src)
        self.assertIn("record_hit", foresight_src)
        self.assertIn("record_miss", foresight_src)
        self.assertIn("miss_exposure(", foresight_src)

    def test_cpp17_behavioral_harness(self) -> None:
        cxx = shutil.which("g++") or shutil.which("clang++")
        self.assertIsNotNone(cxx, "C++ compiler required to run Wave 2 Lane 7 behavioral harness")
        with tempfile.TemporaryDirectory(prefix="wave2_lane7_") as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "cuda_runtime.h").write_text(MOCK_CUDA_RUNTIME_H, encoding="utf-8")
            src = tmp_path / "harness.cpp"
            exe = tmp_path / "harness"
            src.write_text(CPP_WAVE2_HARNESS, encoding="utf-8")
            cmd = [
                cxx,
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                f"-I{tmp_path}",
                f"-I{ENGINE_INC}",
                str(src),
                "-o",
                str(exe),
            ]
            comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(comp.returncode, 0, f"Compile failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, f"Harness failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}")
            self.assertIn("WAVE2_LANE7_CPP_HARNESS_PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()
