#!/usr/bin/env python3
"""Hardware-free regression tests for Lane 5 Priority A: Unified Memory Substrate Overhaul.

Verifies:
  (a) UnifiedMemoryBudget & compute_unified_rx7800xt_budget invariants on
      15872 MiB VRAM + 32 GiB DDR5 RAM (zero overcommit, zero unintended SSD spill,
      dynamic STRATA_HIP_SAFE_CAP_MIB via std::atomic + std::strtol, pin_budget binding).
  (b) Reclaimable prefill scratch tier decoupling without evicting pinned decode experts,
      plus VMM prefill scratch reservation/reclaim accounting.
  (c) ExpertMissExposureStats hit/miss PCIe exposure counters (overlapped vs stalled).
  (d) Static hygiene: zero `static const ... std::getenv`, zero `atoi(getenv)`,
      and balanced `#if/#endif` across all owned C++ files.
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

OWNED_CPP_FILES = [
    ROOT / "engine" / "include" / "strata" / "core" / "pin_budget.hpp",
    ROOT / "engine" / "include" / "strata" / "core" / "ple_residency.hpp",
    ROOT / "engine" / "include" / "strata" / "core" / "expert_cache.hpp",
    ROOT / "engine" / "src" / "core" / "expert_cache.cpp",
    ROOT / "engine" / "src" / "core" / "vmm.cpp",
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
    using cudaError_t = int;
    inline constexpr cudaError_t cudaSuccess = 0;
    inline constexpr cudaError_t cudaErrorMemoryAllocation = 2;
    inline constexpr unsigned cudaHostAllocPortable = 1u;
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

CPP_UNIFIED_BUDGET_HARNESS = textwrap.dedent(
    """\
    #include <cassert>
    #include <cmath>
    #include <cstdint>
    #include <cstdlib>
    #include <iostream>

    #include "strata/core/pin_budget.hpp"
    #include "strata/core/ple_residency.hpp"

    using namespace strata::core;

    static constexpr uint64_t MiB(uint64_t m) { return m * 1048576ull; }
    static constexpr uint64_t GiB(uint64_t g) { return g * 1073741824ull; }

    int main() {
        // 1. Default headless RX 7800 XT cap (15872 MiB) + 32 GiB DDR5 RAM
        unsetenv("STRATA_HIP_SAFE_CAP_MIB");
        set_unified_hip_safe_cap_override_mib(0);
        assert(unified_hip_safe_cap_mib() == 15872ull);
        assert(pin_budget_hip_safe_cap_bytes() == MiB(15872));

        UnifiedMemoryRequest req{};
        req.vram_total_bytes = MiB(15872);
        req.host_ram_total_bytes = GiB(32);
        req.vram_fixed_weights_bytes = MiB(3584);
        req.vram_kv_cache_bytes = MiB(1024);
        req.vram_decode_scratch_bytes = MiB(256);
        req.vram_prefill_scratch_bytes = MiB(512);
        req.vram_headroom_bytes = MiB(256);
        req.total_experts_bytes = MiB(11264);   // 11 GiB routed experts
        req.expert_blob_bytes = MiB(2);         // 2 MiB per expert slot
        req.ram_kv_overflow_bytes = MiB(512);
        req.ram_ple_table_bytes = MiB(2048);
        req.ram_pinned_staging_bytes = MiB(256);
        req.ram_os_headroom_bytes = GiB(4);
        req.allow_intentional_ple_direct_io = true;

        const UnifiedMemoryBudget b = compute_unified_rx7800xt_budget(req);
        assert(b.valid);
        assert(b.zero_ssd_spill_ok);
        assert(!b.vram_overcommit);
        assert(!b.ram_overcommit);
        assert(b.unintended_ssd_spill_bytes == 0ull);
        assert(b.intentional_ple_direct_io_bytes == 0ull);
        assert(b.vram_safe_cap_bytes == MiB(15872));
        assert(b.vram_prefill_scratch_bytes == MiB(512));
        assert(b.vram_total_allocated_bytes + b.vram_unallocated_slack_bytes == b.vram_safe_cap_bytes);
        assert(b.vram_total_allocated_bytes <= b.vram_safe_cap_bytes - b.vram_headroom_bytes);
        assert(b.vram_expert_residency_bytes == b.vram_expert_slots * req.expert_blob_bytes);
        assert(b.vram_expert_residency_bytes + b.ram_expert_staging_bytes == req.total_experts_bytes);
        assert(b.ram_ple_residency_bytes == req.ram_ple_table_bytes);
        assert(b.ram_total_allocated_bytes + b.ram_unallocated_slack_bytes == b.host_ram_effective_bytes);
        assert(b.ram_total_allocated_bytes <= b.host_ram_effective_bytes - b.ram_os_headroom_bytes);

        // 2. Dynamic STRATA_HIP_SAFE_CAP_MIB via std::atomic + std::strtol (no static const cache!)
        setenv("STRATA_HIP_SAFE_CAP_MIB", "15360", 1);
        assert(unified_hip_safe_cap_mib() == 15360ull);
        assert(unified_hip_safe_cap_last_observed_mib() == 15360ull);
        const UnifiedMemoryBudget b_disp = compute_unified_rx7800xt_budget(req);
        assert(b_disp.valid);
        assert(b_disp.vram_safe_cap_bytes == MiB(15360));
        assert(b_disp.vram_expert_residency_bytes < b.vram_expert_residency_bytes);
        assert(b_disp.unintended_ssd_spill_bytes == 0ull);

        // Malformed env falls back safely
        setenv("STRATA_HIP_SAFE_CAP_MIB", "not_a_number", 1);
        assert(unified_hip_safe_cap_mib() == 15872ull);
        setenv("STRATA_HIP_SAFE_CAP_MIB", "-500", 1);
        assert(unified_hip_safe_cap_mib() == 15872ull);
        unsetenv("STRATA_HIP_SAFE_CAP_MIB");

        // Lock-free programmatic override
        set_unified_hip_safe_cap_override_mib(14848ull);
        assert(unified_hip_safe_cap_mib() == 14848ull);
        set_unified_hip_safe_cap_override_mib(0ull);
        assert(unified_hip_safe_cap_mib() == 15872ull);

        // 3. Oversized model triggers deterministic unintended_ssd_spill_bytes > 0 (zero_ssd_spill_ok == false)
        UnifiedMemoryRequest huge = req;
        huge.total_experts_bytes = GiB(45);
        const UnifiedMemoryBudget b_huge = compute_unified_rx7800xt_budget(huge);
        assert(!b_huge.zero_ssd_spill_ok);
        assert(!b_huge.valid);
        assert(b_huge.unintended_ssd_spill_bytes > 0ull);
        assert(b_huge.vram_total_allocated_bytes <= b_huge.vram_safe_cap_bytes);
        assert(b_huge.ram_total_allocated_bytes <= b_huge.host_ram_effective_bytes);
        assert(!pin_budget_apply_unified_plan(b_huge));

        // 4. Intentional PLE direct-IO is separated from unintended SSD spill when allowed
        UnifiedMemoryRequest ple_tight = req;
        ple_tight.ram_ple_table_bytes = GiB(30);
        ple_tight.allow_intentional_ple_direct_io = true;
        const UnifiedMemoryBudget b_ple_ok = compute_unified_rx7800xt_budget(ple_tight);
        assert(b_ple_ok.zero_ssd_spill_ok);
        assert(b_ple_ok.unintended_ssd_spill_bytes == 0ull);
        assert(b_ple_ok.intentional_ple_direct_io_bytes > 0ull);

        ple_tight.allow_intentional_ple_direct_io = false;
        const UnifiedMemoryBudget b_ple_spill = compute_unified_rx7800xt_budget(ple_tight);
        assert(!b_ple_spill.zero_ssd_spill_ok);
        assert(b_ple_spill.unintended_ssd_spill_bytes > 0ull);

        // 5. pin_budget unified plan binding + lock-free atomic charge/release
        pin_budget_clear_unified_plan();
        assert(!pin_budget_unified_plan_active());
        assert(pin_budget_apply_unified_plan(b));
        assert(pin_budget_unified_plan_active());
        assert(pin_budget_unified_vram_cap_bytes() == MiB(15872));
        const uint64_t pin_lim = pin_budget_unified_pinned_limit_bytes();
        assert(pin_lim == b.total_pinned_ram_budget_bytes());
        assert(pin_budget_try_charge_unified(MiB(128)));
        assert(pin_budget_unified_pinned_live_bytes() == MiB(128));
        assert(!pin_budget_try_charge_unified(pin_lim));
        pin_budget_release_unified(MiB(128));
        assert(pin_budget_unified_pinned_live_bytes() == 0ull);
        pin_budget_clear_unified_plan();

        std::cout << "UNIFIED_BUDGET_PASS\\n";
        return 0;
    }
    """
)

CPP_PREFILL_AND_EXPOSURE_HARNESS = textwrap.dedent(
    """\
    #include <cassert>
    #include <cmath>
    #include <cstdint>
    #include <iostream>

    #include "strata/core/expert_cache.hpp"

    using namespace strata::core;

    static constexpr uint64_t MiB(uint64_t m) { return m * 1048576ull; }

    int main() {
        // 1. Prefill scratch reclaimability without evicting pinned decode experts
        PrefillScratchTierController tier;
        tier.set_budget_bytes(MiB(512));
        tier.set_pinned_decode_slots(4105);

        // Burst within reclaimable tier succeeds; pinned decode slots untouched
        assert(tier.try_acquire(MiB(256)));
        assert(tier.pinned_decode_slots() == 4105);
        PrefillScratchStats s1 = tier.stats();
        assert(s1.active);
        assert(s1.active_bytes == MiB(256));
        assert(s1.peak_bytes == MiB(256));
        assert(s1.pinned_decode_slots == 4105);

        // Second concurrent burst that would exceed 512 MiB is refused (NEVER evicts decode experts)
        assert(!tier.try_acquire(MiB(300)));
        assert(tier.pinned_decode_slots() == 4105);
        PrefillScratchStats s2 = tier.stats();
        assert(s2.rejected_over_budget == 1ull);
        assert(s2.active_bytes == MiB(256));

        // Reclaim releases transient prefill scratch while preserving 100% of pinned decode slots
        const uint64_t reclaimed = tier.reclaim();
        assert(reclaimed == MiB(256));
        assert(tier.pinned_decode_slots() == 4105);
        PrefillScratchStats s3 = tier.stats();
        assert(!s3.active);
        assert(s3.active_bytes == 0ull);
        assert(s3.reclaim_count == 1ull);
        assert(s3.pinned_decode_slots == 4105);

        // Re-acquiring full 512 MiB after reclaim works cleanly
        assert(tier.try_acquire(MiB(512)));
        assert(tier.stats().peak_bytes == MiB(512));
        assert(tier.reclaim() == MiB(512));
        assert(tier.stats().reclaim_count == 2ull);
        assert(tier.pinned_decode_slots() == 4105);

        // 2. VMM prefill scratch reservation/reclaim accounting (linked from vmm.cpp)
        assert(vmm_prefill_scratch_live_bytes() == 0ull);
        assert(vmm_prefill_scratch_reserve_bytes(MiB(128)));
        assert(vmm_prefill_scratch_live_bytes() == MiB(128));
        vmm_prefill_scratch_reclaim_bytes(MiB(128));
        assert(vmm_prefill_scratch_live_bytes() == 0ull);

        // 3. ExpertMissExposureStats counters (hit, overlapped miss, stalled miss, exposed PCIe bytes)
        ExpertMissExposureTracker tracker;
        tracker.record_hit(MiB(2));
        tracker.record_hit(MiB(2));
        tracker.record_hit(MiB(2));
        tracker.record_miss(MiB(2), true);   // overlapped PCIe transfer
        tracker.record_miss(MiB(3), false);  // stalled PCIe transfer

        const ExpertMissExposureStats st = tracker.snapshot();
        assert(st.hit_count == 3ull);
        assert(st.miss_count == 2ull);
        assert(st.overlapped_miss_count == 1ull);
        assert(st.stalled_miss_count == 1ull);
        assert(st.total_hit_bytes == MiB(6));
        assert(st.overlapped_pcie_bytes == MiB(2));
        assert(st.stalled_pcie_bytes == MiB(3));
        assert(st.exposed_pcie_bytes == MiB(5));
        assert(std::fabs(st.hit_rate() - 0.6) < 1e-9);
        assert(std::fabs(st.stalled_miss_ratio() - 0.5) < 1e-9);

        tracker.reset();
        const ExpertMissExposureStats z = tracker.snapshot();
        assert(z.hit_count == 0ull && z.miss_count == 0ull && z.exposed_pcie_bytes == 0ull);

        std::cout << "PREFILL_AND_EXPOSURE_PASS\\n";
        return 0;
    }
    """
)


class TestArchRedesignUnifiedMemoryBudget(unittest.TestCase):
    """Hardware-free regression suite for Lane 5 Unified Memory Substrate Overhaul."""

    def _compiler(self) -> str:
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("No C++ compiler (g++/clang++) available in PATH")
        return compiler

    def test_a_unified_budget_rx7800xt_invariants(self) -> None:
        compiler = self._compiler()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mock_inc = tmp_dir / "mock_inc"
            mock_inc.mkdir()
            (mock_inc / "cuda_runtime.h").write_text(MOCK_CUDA_RUNTIME_H, encoding="utf-8")
            src = tmp_dir / "test_unified_budget.cpp"
            exe = tmp_dir / "test_unified_budget"
            src.write_text(CPP_UNIFIED_BUDGET_HARNESS, encoding="utf-8")

            cmd = [
                compiler,
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                f"-I{ENGINE_INC}",
                f"-I{mock_inc}",
                str(src),
                "-o",
                str(exe),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"Compile failed:\n{res.stderr}")

            run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, f"Run failed:\nstdout={run.stdout}\nstderr={run.stderr}")
            self.assertIn("UNIFIED_BUDGET_PASS", run.stdout)

    def test_b_and_c_prefill_scratch_reclaim_and_miss_exposure(self) -> None:
        compiler = self._compiler()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = tmp_dir / "test_prefill_exposure.cpp"
            exe = tmp_dir / "test_prefill_exposure"
            src.write_text(CPP_PREFILL_AND_EXPOSURE_HARNESS, encoding="utf-8")

            vmm_cpp = ROOT / "engine" / "src" / "core" / "vmm.cpp"
            cmd = [
                compiler,
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-DSTRATA_GPU_METAL=1",
                f"-I{ENGINE_INC}",
                str(src),
                str(vmm_cpp),
                "-o",
                str(exe),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"Compile failed:\n{res.stderr}")

            run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, f"Run failed:\nstdout={run.stdout}\nstderr={run.stderr}")
            self.assertIn("PREFILL_AND_EXPOSURE_PASS", run.stdout)

    def test_d_static_env_and_preprocessor_hygiene(self) -> None:
        static_const_getenv_re = re.compile(r"\bstatic\s+const\b[^\n;]*\bgetenv\s*\(")
        atoi_re = re.compile(r"\b(?:std::)?atoi\s*\(")

        for path in OWNED_CPP_FILES:
            self.assertTrue(path.exists(), f"Missing owned file: {path}")
            content = path.read_text(encoding="utf-8")

            self.assertIsNone(
                static_const_getenv_re.search(content),
                f"Forbidden `static const ... getenv(...)` found in {path.name}",
            )
            self.assertIsNone(
                atoi_re.search(content),
                f"Forbidden `atoi(...)` found in {path.name}; use std::strtol instead",
            )

            ok, msg = _check_balanced_preprocessor(path)
            self.assertTrue(ok, msg)

        # Verify key unified memory & decoupling symbols are present in their owned files
        ple_txt = (ROOT / "engine" / "include" / "strata" / "core" / "ple_residency.hpp").read_text(encoding="utf-8")
        pin_txt = (ROOT / "engine" / "include" / "strata" / "core" / "pin_budget.hpp").read_text(encoding="utf-8")
        ec_hpp = (ROOT / "engine" / "include" / "strata" / "core" / "expert_cache.hpp").read_text(encoding="utf-8")
        ec_cpp = (ROOT / "engine" / "src" / "core" / "expert_cache.cpp").read_text(encoding="utf-8")
        vmm_cpp = (ROOT / "engine" / "src" / "core" / "vmm.cpp").read_text(encoding="utf-8")

        self.assertIn("struct UnifiedMemoryBudget", ple_txt)
        self.assertIn("compute_unified_rx7800xt_budget", ple_txt)
        self.assertIn("STRATA_HIP_SAFE_CAP_MIB", ple_txt)
        self.assertIn("std::strtol", ple_txt)
        self.assertIn("std::atomic", ple_txt)

        self.assertIn("pin_budget_apply_unified_plan", pin_txt)
        self.assertIn("std::atomic", pin_txt)

        self.assertIn("struct ExpertMissExposureStats", ec_hpp)
        self.assertIn("class PrefillScratchTierController", ec_hpp)
        self.assertIn("acquire_prefill_scratch", ec_hpp)
        self.assertIn("reclaim_prefill_scratch", ec_hpp)

        self.assertIn("ExpertCache::acquire_prefill_scratch", ec_cpp)
        self.assertIn("ExpertCache::reclaim_prefill_scratch", ec_cpp)
        self.assertIn("STRATA_HIP_SAFE_CAP_MIB", ec_cpp)
        self.assertIn("std::strtol", ec_cpp)

        self.assertIn("STRATA_HIP_SAFE_CAP_MIB", vmm_cpp)
        self.assertIn("vmm_prefill_scratch_reserve_bytes", vmm_cpp)
        self.assertIn("vmm_prefill_scratch_reclaim_bytes", vmm_cpp)
        self.assertIn("std::strtol", vmm_cpp)


if __name__ == "__main__":
    unittest.main()
