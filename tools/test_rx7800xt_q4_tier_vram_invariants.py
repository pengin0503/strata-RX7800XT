#!/usr/bin/env python3
"""Hardware-free invariants for RX 7800 XT (gfx1101, 16 GiB VRAM / ROCm 10.2) q4_tier VRAM tiering.

Verifies:
  1. Single-GPU 16 GiB VRAM tiering budget invariants (safe cap enforcement even under vram_frac >= 0,
     metadata table overhead accounting, 512 MiB auto-headroom on <=16 GiB discrete cards, and
     fragmentation-free tail-packing conservation).
  2. Redundant-transfer & migration guards (idempotent residency short-circuit in load_experts,
     pre-reallocation pool release + rollback, external-linkage clear_ro_ssd_stager, layer-level
     RO-SSD residency fast-path, true LRU ring eviction, pointer-diff slab_tab H2D guard,
     right-sized staging buffers, ring-slot slack cap, and direct host-only window reads).
  3. Dynamic env hygiene (zero `static const ... std::getenv`, zero raw `atoi(getenv)`,
     zero stale `static std::atomic` env caching in tier env helpers).
  4. RDNA3 static audits (`audit_shared_align.py` and `audit_rdna3_roofline.py --audit`
     both report `P0=0 P1=0 P2=0` on `engine/src/q4lite/q4_tier.cu`).
"""
from __future__ import annotations

import math
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
Q4_TIER_HPP = ROOT / "engine" / "src" / "q4lite" / "q4_tier.hpp"
Q4_TIER_CPP = ROOT / "engine" / "src" / "q4lite" / "q4_tier.cpp"
Q4_TIER_CU = ROOT / "engine" / "src" / "q4lite" / "q4_tier.cu"
AUDIT_SHARED_ALIGN = ROOT / "tools" / "audit_shared_align.py"
AUDIT_ROOFLINE = ROOT / "tools" / "audit_rdna3_roofline.py"

MIB = 1 << 20
GIB = 1 << 30
U64_MAX = (1 << 64) - 1
DEFAULT_16GIB_HEADROOM = 512 * MIB
TABLE_GRANULARITY = 4096


def model_compute_effective_vram_budget(
    *,
    total_expert_bytes: int,
    requested_budget: int = U64_MAX,
    vram_frac: float = -1.0,
    free_vram_bytes: int = 0,
    total_vram_bytes: int = 0,
    safe_cap_mib: int = 0,
    headroom_mib: int = 0,
    table_overhead_bytes: int = 0,
    integrated: bool = False,
) -> int:
    if total_expert_bytes == 0:
        return 0
    table_pad = (
        (table_overhead_bytes + TABLE_GRANULARITY - 1) & ~(TABLE_GRANULARITY - 1)
        if table_overhead_bytes > 0
        else 0
    )
    use_frac = math.isfinite(vram_frac) and vram_frac >= 0.0
    if use_frac:
        clamped = min(max(vram_frac, 0.0), 1.0)
        budget = int(clamped * float(total_expert_bytes))
    else:
        budget = requested_budget

    if safe_cap_mib > 0 and total_vram_bytes > 0:
        cap_bytes = safe_cap_mib * MIB
        used = total_vram_bytes - free_vram_bytes if total_vram_bytes > free_vram_bytes else 0
        safe_rem = cap_bytes - used if cap_bytes > used else 0
        safe_rem = safe_rem - table_pad if safe_rem > table_pad else 0
        budget = min(budget, safe_rem)

    if not integrated and total_vram_bytes > 0:
        avail = free_vram_bytes - table_pad if free_vram_bytes > table_pad else 0
        reserve = headroom_mib * MIB if headroom_mib > 0 else 0
        if (
            reserve == 0
            and not use_frac
            and requested_budget == U64_MAX
            and safe_cap_mib == 0
            and total_vram_bytes <= 16 * GIB
        ):
            reserve = DEFAULT_16GIB_HEADROOM
        avail = avail - reserve if avail > reserve else 0
        budget = min(budget, avail)

    return min(budget, total_expert_bytes)


def model_plan_expert_tiers(
    slab_bytes: list[int],
    order: list[int],
    vram_budget: int,
    pinned_ram_cap: int,
    allow_ro_ssd: bool,
) -> tuple[list[int], int, int, int]:
    n = len(slab_bytes)
    tier = [1] * n
    if n == 0:
        return tier, 0, 0, 0
    total = sum(slab_bytes)
    nonzeros = [b for b in slab_bytes if b > 0]
    min_nonzero = min(nonzeros) if nonzeros else 0
    has_zero = any(b == 0 for b in slab_bytes)
    ord_list = order if len(order) == n and len(set(order)) == n and all(0 <= k < n for k in order) else list(range(n))

    vram_bytes = 0
    if vram_budget >= total:
        tier = [0] * n
        vram_bytes = total
    elif vram_budget >= min_nonzero or has_zero:
        for k in ord_list:
            b = slab_bytes[k]
            if b == 0:
                tier[k] = 0
                continue
            if vram_bytes + b > vram_budget:
                if not has_zero and (vram_budget - vram_bytes) < min_nonzero:
                    break
                continue
            tier[k] = 0
            vram_bytes += b

    non_vram = total - vram_bytes
    if not allow_ro_ssd or pinned_ram_cap == 0 or non_vram <= pinned_ram_cap:
        return tier, vram_bytes, non_vram, 0

    host_bytes = 0
    ssd_bytes = 0
    for k in ord_list:
        if tier[k] == 0:
            continue
        b = slab_bytes[k]
        if host_bytes + b <= pinned_ram_cap:
            tier[k] = 1
            host_bytes += b
        else:
            tier[k] = 2
            ssd_bytes += b
    return tier, vram_bytes, host_bytes, ssd_bytes


class TestRx7800XtQ4TierVramInvariants(unittest.TestCase):
    def setUp(self):
        self.hpp = Q4_TIER_HPP.read_text(encoding="utf-8")
        self.cpp = Q4_TIER_CPP.read_text(encoding="utf-8")
        self.cu = Q4_TIER_CU.read_text(encoding="utf-8")

    def test_tier_budget_and_planner_apis_declared_and_wired(self):
        for sym in (
            "struct TierBudgetConfig",
            "struct TierPlacementSummary",
            "struct TierTransferStats",
            "compute_effective_vram_budget(",
            "plan_expert_tiers(",
            "q4_tier_transfer_stats()",
        ):
            self.assertIn(sym, self.hpp, f"Missing {sym} in q4_tier.hpp")

        self.assertIn("compute_effective_vram_budget(", self.cpp)
        self.assertIn("plan_expert_tiers(", self.cpp)
        self.assertIn("compute_effective_vram_budget(bcfg)", self.cu)
        self.assertIn("plan_expert_tiers(slab_bytes, plan.order, budget, pinned_cap, allow_ro_ssd, tier)", self.cu)
        self.assertIn("TierTransferStats q4_tier_transfer_stats() noexcept", self.cu)

    def test_16gib_vram_budget_invariants_property(self):
        rng = random.Random(780010)
        rx7800xt_total = 16 * GIB
        for _ in range(1500):
            total_experts = rng.randint(1 * GIB, 24 * GIB)
            used_vram = rng.randint(0, rx7800xt_total)
            free_vram = rx7800xt_total - used_vram
            safe_cap_mib = rng.choice([0, 14848, 15360, 15872])
            headroom_mib = rng.choice([0, 256, 512])
            table_overhead = rng.randint(0, 2 * MIB)
            use_frac = rng.random() < 0.4
            vram_frac = rng.uniform(0.0, 1.2) if use_frac else -1.0
            req_budget = U64_MAX if rng.random() < 0.4 else rng.randint(0, 20 * GIB)

            eff = model_compute_effective_vram_budget(
                total_expert_bytes=total_experts,
                requested_budget=req_budget,
                vram_frac=vram_frac,
                free_vram_bytes=free_vram,
                total_vram_bytes=rx7800xt_total,
                safe_cap_mib=safe_cap_mib,
                headroom_mib=headroom_mib,
                table_overhead_bytes=table_overhead,
                integrated=False,
            )
            table_pad = (
                (table_overhead + TABLE_GRANULARITY - 1) & ~(TABLE_GRANULARITY - 1)
                if table_overhead > 0
                else 0
            )
            self.assertGreaterEqual(eff, 0)
            self.assertLessEqual(eff, total_experts)
            # Never exceed free VRAM minus table overhead.
            self.assertLessEqual(eff + (table_pad if eff > 0 else 0), free_vram)
            # Safe cap MUST hold even when vram_frac >= 0.
            if safe_cap_mib > 0:
                cap_bytes = safe_cap_mib * MIB
                if eff > 0:
                    self.assertLessEqual(used_vram + eff + table_pad, cap_bytes)
                elif used_vram + table_pad >= cap_bytes:
                    self.assertEqual(eff, 0)
            # Default 512 MiB headroom on unbudgeted 16 GiB discrete GPU.
            if not use_frac and req_budget == U64_MAX and safe_cap_mib == 0 and headroom_mib == 0:
                expected_cap = max(0, free_vram - table_pad - DEFAULT_16GIB_HEADROOM)
                self.assertLessEqual(eff, expected_cap)

    def test_tail_packing_conservation_and_slack_bound(self):
        rng = random.Random(780011)
        for _ in range(300):
            n = rng.randint(16, 128)
            slabs = [rng.randint(256 * 1024, 2 * MIB) for _ in range(n)]
            order = list(range(n))
            rng.shuffle(order)
            total = sum(slabs)
            vram_budget = rng.randint(0, total + MIB)
            ram_cap = rng.randint(0, total)
            allow_ssd = rng.choice([False, True])
            tier, vb, hb, sb = model_plan_expert_tiers(slabs, order, vram_budget, ram_cap, allow_ssd)
            self.assertEqual(vb + hb + sb, total)
            self.assertLessEqual(vb, vram_budget)
            # Tail-packing invariant: no unplaced slab can fit into remaining VRAM slack.
            slack = vram_budget - vb
            for k, t in enumerate(tier):
                if t != 0:
                    self.assertGreater(slabs[k], slack, "Tail-packing missed a slab that fits VRAM slack")

    def test_native_cpp_budget_and_planner_execution(self):
        gxx = shutil.which("g++")
        if gxx is None:
            self.skipTest("g++ not available for native C++ execution check")

        # Compile a standalone harness directly testing compute_effective_vram_budget and plan_expert_tiers
        # from q4_tier.cpp (extracting those two pure functions alongside q4_tier.hpp types).
        harness = r'''
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace strata::q4lite {
struct Q4File {};
struct TierBudgetConfig {
    uint64_t total_expert_bytes = 0;
    uint64_t requested_budget = ~0ull;
    double vram_frac = -1.0;
    uint64_t free_vram_bytes = 0;
    uint64_t total_vram_bytes = 0;
    uint64_t safe_cap_mib = 0;
    uint64_t headroom_mib = 0;
    uint64_t table_overhead_bytes = 0;
    bool integrated = false;
};
struct TierPlacementSummary {
    uint64_t vram_bytes = 0;
    uint64_t host_bytes = 0;
    uint64_t ssd_bytes = 0;
    uint64_t max_ssd_slab_bytes = 0;
    int vram_count = 0;
    int host_count = 0;
    int ssd_count = 0;
};
constexpr uint64_t kDefault16GiBHeadroomBytes = 512ull << 20;
constexpr uint64_t kTableGranularityBytes = 4096ull;
'''
        m_budget = re.search(
            r"uint64_t compute_effective_vram_budget\(const TierBudgetConfig& cfg\) noexcept \{.*?\n\}",
            self.cpp,
            re.DOTALL,
        )
        m_plan = re.search(
            r"TierPlacementSummary plan_expert_tiers\(.*?\n\}",
            self.cpp,
            re.DOTALL,
        )
        self.assertIsNotNone(m_budget, "compute_effective_vram_budget body not found in q4_tier.cpp")
        self.assertIsNotNone(m_plan, "plan_expert_tiers body not found in q4_tier.cpp")

        harness += "\n" + m_budget.group(0) + "\n\n" + m_plan.group(0) + "\n}  // namespace\n"
        harness += r'''
int main() {
    using namespace strata::q4lite;
    constexpr uint64_t MiB = 1ull << 20;
    constexpr uint64_t GiB = 1ull << 30;

    // Case 1: Display RX 7800 XT (15360 MiB cap) with aggressive vram_frac=0.95 must STILL clamp to safe cap.
    {
        TierBudgetConfig c;
        c.total_expert_bytes = 15000ull * MiB;
        c.vram_frac = 0.95;
        c.total_vram_bytes = 16ull * GiB;
        c.free_vram_bytes = 12000ull * MiB;  // 4384 MiB already used
        c.safe_cap_mib = 15360;
        c.table_overhead_bytes = 256ull << 10;
        const uint64_t b = compute_effective_vram_budget(c);
        const uint64_t expected = (15360ull - 4384ull) * MiB - (256ull << 10);
        assert(b == expected);
    }

    // Case 2: Already over safe cap must return 0 without unsigned underflow.
    {
        TierBudgetConfig c;
        c.total_expert_bytes = 10ull * GiB;
        c.total_vram_bytes = 16ull * GiB;
        c.free_vram_bytes = 512ull * MiB;  // 15872 MiB already used
        c.safe_cap_mib = 15360;
        c.table_overhead_bytes = 128ull << 10;
        assert(compute_effective_vram_budget(c) == 0);
    }

    // Case 3: Unbudgeted 16 GiB discrete card auto-reserves 512 MiB headroom + table overhead.
    {
        TierBudgetConfig c;
        c.total_expert_bytes = 14ull * GiB;
        c.requested_budget = ~0ull;
        c.total_vram_bytes = 16ull * GiB;
        c.free_vram_bytes = 12ull * GiB;
        c.table_overhead_bytes = 4096;
        const uint64_t b = compute_effective_vram_budget(c);
        assert(b == (12ull * GiB - 512ull * MiB - 4096));
    }

    // Case 4: Tail-packing fills VRAM slack with smaller hot slabs and spills overflow to RAM/RO-SSD.
    {
        std::vector<uint64_t> slabs = { 5 * MiB, 5 * MiB, 2 * MiB, 2 * MiB, 1 * MiB };
        std::vector<uint32_t> order = { 0, 1, 2, 3, 4 };
        std::vector<uint8_t> tier;
        const auto s = plan_expert_tiers(slabs, order, 8 * MiB, 5 * MiB, true, tier);
        // Slab 0 (5 MiB) + Slab 2 (2 MiB) + Slab 4 (1 MiB) = 8 MiB exact VRAM fill!
        assert(s.vram_bytes == 8 * MiB);
        assert(s.vram_count == 3);
        assert(tier[0] == 0 && tier[2] == 0 && tier[4] == 0);
        // Slab 1 (5 MiB) -> RAM, Slab 3 (2 MiB) -> RO-SSD
        assert(s.host_bytes == 5 * MiB && s.host_count == 1 && tier[1] == 1);
        assert(s.ssd_bytes == 2 * MiB && s.ssd_count == 1 && tier[3] == 2);
        assert(s.max_ssd_slab_bytes == 2 * MiB);
    }
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "tier_harness.cpp"
            exe = Path(td) / "tier_harness"
            src.write_text(harness, encoding="utf-8")
            cp = subprocess.run(
                [gxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cp.returncode, 0, f"g++ compile failed:\n{cp.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, f"tier_harness failed:\n{run.stderr}")

    def test_redundant_transfer_and_migration_guards_present(self):
        # 1. Idempotent residency short-circuit in load_experts()
        self.assertIn("residency_matches(", self.cu)
        self.assertIn("record_residency(", self.cu)
        self.assertIn("g_redundant_load_skips.fetch_add(", self.cu)
        self.assertIn("g_redundant_load_bytes_saved.fetch_add(", self.cu)

        # 2. Pre-reallocation pool release + failure rollback (avoid 2x VRAM peak on 16 GiB)
        self.assertIn("rollback_pools", self.cu)
        load_pos = self.cu.find("bool GpuModel::load_experts(")
        res_pos = self.cu.find("if (residency_matches(", load_pos)
        free_pos = self.cu.find("if (sec4_) { cudaFree(sec4_); sec4_ = nullptr; }", load_pos)
        malloc_pos = self.cu.find("cudaMalloc(reinterpret_cast<void**>(&sec4_)", load_pos)
        self.assertGreater(res_pos, load_pos)
        self.assertGreater(free_pos, res_pos, "must check residency match before freeing existing pools")
        self.assertGreater(malloc_pos, free_pos, "must free prior pools before allocating new sec4_ pool")

        # 3. External-linkage clear_ro_ssd_stager(GpuModel* m) outside anonymous namespace
        anon_close = self.cu.find("}  // namespace\n")
        clear_def = self.cu.find("void clear_ro_ssd_stager(GpuModel* m)")
        self.assertGreater(anon_close, 0)
        self.assertGreater(clear_def, anon_close, "clear_ro_ssd_stager must have external linkage for q4_model.cu")
        self.assertIn("reg.residency_by_model.erase(m);", self.cu[clear_def:clear_def + 400])

        # 4. Layer-level RO-SSD residency fast-path (skip D2H + cudaStreamSynchronize)
        stage_pos = self.cu.find("bool stage(int il, int n_pairs")
        fast_pos = self.cu.find("layer_has_ssd_[static_cast<size_t>(il)] == 0u", stage_pos)
        d2h_pos = self.cu.find("cudaMemcpyDeviceToHost", stage_pos)
        self.assertGreater(fast_pos, stage_pos)
        self.assertLess(fast_pos, d2h_pos, "layer_has_ssd_ fast-path must precede D2H routing readback")

        # 5. True LRU eviction & pointer-diff H2D slab_tab guard
        self.assertIn("best_stamp", self.cu)
        self.assertIn("d_tab_shadow_", self.cu)
        self.assertIn("g_redundant_slab_tab_updates_skipped.fetch_add(", self.cu)

        # 6. Slack cutting: ring slots capped to ssd_count, 1x vs 2x staging buffer, direct host-only window reads
        self.assertIn("std::min<int>(std::max(req_slots, 1), std::max(ssd_count, 1))", self.cu)
        self.assertIn("const int n_stage_bufs = (vram_bytes > half_stage) ? 2 : 1;", self.cu)
        self.assertIn("if (!window_has_vram)", self.cu)
        self.assertIn("g_direct_host_window_reads.fetch_add(", self.cu)

    def test_dynamic_env_hygiene_zero_static_const_or_stale_cache_or_atoi(self):
        static_getenv_re = re.compile(r"static\s+const\b[^;\n]*\bgetenv\s*\(")
        raw_atoi_re = re.compile(r"\batoi\s*\(\s*(?:std::)?getenv\s*\(")
        for path, text in ((Q4_TIER_HPP, self.hpp), (Q4_TIER_CPP, self.cpp), (Q4_TIER_CU, self.cu)):
            for lineno, line in enumerate(text.splitlines(), 1):
                code = line.split("//", 1)[0]
                self.assertIsNone(
                    static_getenv_re.search(code),
                    f"static-const-getenv violation at {path.name}:{lineno}",
                )
                self.assertIsNone(
                    raw_atoi_re.search(code),
                    f"raw-atoi-getenv violation at {path.name}:{lineno}",
                )

        # Verify tier env helpers have NO stale `static std::atomic` cache.
        for fn in (
            "tier_hip_safe_cap_mib",
            "tier_vram_headroom_mib",
            "tier_ram_budget_mib",
            "tier_ro_ssd_enabled",
            "tier_ro_ssd_ring_slots",
        ):
            m = re.search(rf"{fn}\s*\(\s*\)\s*\{{(.*?)\n\}}", self.cu, re.DOTALL)
            self.assertIsNotNone(m, f"Helper {fn}() not found in q4_tier.cu")
            self.assertNotIn(
                "static std::atomic",
                m.group(1),
                f"{fn}() must read env dynamically instead of caching in static std::atomic",
            )

        for env_name in (
            "STRATA_HIP_SAFE_CAP_MIB",
            "STRATA_SAFE_HIP_CAP_MIB",
            "STRATA_VRAM_CAP_MIB",
            "STRATA_Q4_VRAM_HEADROOM_MIB",
            "STRATA_Q4_RAM_BUDGET_MIB",
            "STRATA_Q4_RO_SSD_TIER",
            "STRATA_STRICT_ZERO_SSD",
            "STRATA_Q4_RO_SSD_RING_SLOTS",
        ):
            self.assertIn(f'"{env_name}"', self.cu, f"Expected dynamic env lookup for {env_name}")

    def test_rdna3_static_audits_p0_p1_p2_zero(self):
        align_run = subprocess.run(
            [sys.executable, str(AUDIT_SHARED_ALIGN), str(Q4_TIER_CU)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(align_run.returncode, 0, f"audit_shared_align failed:\n{align_run.stdout}\n{align_run.stderr}")
        self.assertIn("P0=0 P1=0 P2=0", align_run.stdout)

        roof_run = subprocess.run(
            [sys.executable, str(AUDIT_ROOFLINE), "--audit", str(Q4_TIER_CU)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(roof_run.returncode, 0, f"audit_rdna3_roofline failed:\n{roof_run.stdout}\n{roof_run.stderr}")
        self.assertIn("P0=0 P1=0 P2=0", roof_run.stdout)


if __name__ == "__main__":
    unittest.main()
