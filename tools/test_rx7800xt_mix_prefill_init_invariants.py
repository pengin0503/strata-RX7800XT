#!/usr/bin/env python3
"""Invariants for RX 7800 XT model-agnostic & quant-agnostic MixRuntime init, prefill, and workspace reuse.

Covers pengin0503/strata-RX7800XT R53 Stream 5:
  - engine/src/mix/mix_prefill_workspace.hpp
  - engine/src/mix/mix_runtime_prefill.inl
  - engine/src/mix/mix_runtime_init.inl

Verifies:
  1. Workspace reuse policy & aggregate contract in mix_prefill_workspace.hpp (including C++20 compile/run check).
  2. Bounded GPU/host prefill arena reuse, non-doubling 16 GiB VRAM growth, p_rctr zero-fill elision,
     PLE host buffer reuse, division-free host router scatter, and single final stream sync in mix_runtime_prefill.inl.
  3. Non-blocking streams, disable-timing events, single bulk GDN state memset (no 30x double-memset),
     coalesced hybrid KV VRAM/pinned RAM slabs, has_ple-guarded PLE allocations, and async LoRA H2D uploads
     in mix_runtime_init.inl.
  4. Dynamic env hygiene across all 3 files (zero static const ... getenv, zero raw atoi(getenv), zero hipDeviceSynchronize).
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_HPP = ROOT / "engine" / "src" / "mix" / "mix_prefill_workspace.hpp"
PREFILL_INL = ROOT / "engine" / "src" / "mix" / "mix_runtime_prefill.inl"
INIT_INL = ROOT / "engine" / "src" / "mix" / "mix_runtime_init.inl"
TARGET_FILES = (WORKSPACE_HPP, PREFILL_INL, INIT_INL)


def _strip_comments(src: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", no_block)


class TestRx7800xtMixPrefillInitInvariants(unittest.TestCase):
    def setUp(self):
        self.texts = {p: p.read_text(encoding="utf-8") for p in TARGET_FILES}
        self.codes = {p: _strip_comments(txt) for p, txt in self.texts.items()}

    def test_workspace_header_reuse_policy_and_cpp20_contract(self):
        hpp = self.codes[WORKSPACE_HPP]
        for sym in (
            "align_up_64",
            "align_up_256",
            "struct PrefillWorkspace",
            "covers(const PrefillWorkspace& req)",
            "struct PrefillWorkspaceReusePolicy",
            "kDefaultGpuRetainCapBytes",
            "kDefaultHostRetainCapBytes",
            "can_reuse_capacity(",
            "should_retain_after_prefill(",
            "rctr_elems_needed(",
            "needs_rctr_zero(",
        ):
            self.assertIn(sym, hpp, f"mix_prefill_workspace.hpp missing {sym}")

        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("No C++ compiler available in PATH")

        harness = r"""
#include "mix_prefill_workspace.hpp"
#include <cstdio>
#include <type_traits>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    using strata::mix::PrefillWorkspace;
    using strata::mix::PrefillWorkspaceReusePolicy;
    using strata::mix::align_up_64;
    using strata::mix::align_up_256;

    static_assert(std::is_aggregate_v<PrefillWorkspace>, "PrefillWorkspace must remain an aggregate");
    static_assert(align_up_64(0) == 0 && align_up_64(1) == 64 && align_up_64(64) == 64 && align_up_64(65) == 128);
    static_assert(align_up_256(0) == 0 && align_up_256(1) == 256 && align_up_256(256) == 256 && align_up_256(257) == 512);

    // Exhaustive covers() and equality verification across all 32x32 combinations.
    for (int a = 0; a < 32; ++a) {
        const PrefillWorkspace wa{(a & 1) != 0, (a & 2) != 0, (a & 4) != 0, (a & 8) != 0, (a & 16) != 0};
        CHECK(wa == wa);
        CHECK(!(wa != wa));
        CHECK(wa.covers(wa));
        for (int b = 0; b < 32; ++b) {
            const PrefillWorkspace wb{(b & 1) != 0, (b & 2) != 0, (b & 4) != 0, (b & 8) != 0, (b & 16) != 0};
            CHECK((wa == wb) == (a == b));
            if (wa.covers(wb)) {
                if (wb.rotation()) CHECK(wa.rotation());
                if (wb.lora_or_unfused()) CHECK(wa.lora_or_unfused());
                if (wb.slots()) CHECK(wa.slots());
                if (wb.scatter()) CHECK(wa.scatter());
                if (wb.host_plan()) CHECK(wa.host_plan());
                if (wb.layer_lora) CHECK(wa.layer_lora);
                if (wb.gpu_router) CHECK(wa.gpu_router);
            }
        }
    }

    // Reuse policy invariants
    CHECK(!PrefillWorkspaceReusePolicy::can_reuse_capacity(0, 0));
    CHECK(!PrefillWorkspaceReusePolicy::can_reuse_capacity(1024, 2048));
    CHECK(PrefillWorkspaceReusePolicy::can_reuse_capacity(2048, 2048));
    CHECK(PrefillWorkspaceReusePolicy::can_reuse_capacity(4096, 2048));

    CHECK(!PrefillWorkspaceReusePolicy::should_retain_after_prefill(64ULL << 20, 128ULL << 20, false));
    CHECK(PrefillWorkspaceReusePolicy::should_retain_after_prefill(64ULL << 20, 128ULL << 20, true));
    CHECK(PrefillWorkspaceReusePolicy::should_retain_after_prefill(128ULL << 20, 128ULL << 20, true));
    CHECK(!PrefillWorkspaceReusePolicy::should_retain_after_prefill(129ULL << 20, 128ULL << 20, true));
    CHECK(!PrefillWorkspaceReusePolicy::should_retain_after_prefill(1024, 0, true));

    // rctr_elems_needed: 0 when all chunks use WMMA/SGEMM router, exact tail/chunk otherwise.
    CHECK(PrefillWorkspaceReusePolicy::rctr_elems_needed(512, 512, true, true) == 0);
    CHECK(PrefillWorkspaceReusePolicy::rctr_elems_needed(1024, 512, true, true) == 0);
    CHECK(PrefillWorkspaceReusePolicy::rctr_elems_needed(528, 512, true, true) == 0);
    CHECK(PrefillWorkspaceReusePolicy::rctr_elems_needed(520, 512, true, true) == 8);
    CHECK(PrefillWorkspaceReusePolicy::rctr_elems_needed(10, 512, true, true) == 10);
    CHECK(PrefillWorkspaceReusePolicy::rctr_elems_needed(100, 64, true, false) == 36);
    CHECK(PrefillWorkspaceReusePolicy::rctr_elems_needed(128, 64, true, false) == 0);
    CHECK(PrefillWorkspaceReusePolicy::rctr_elems_needed(100, 64, false, false) == 64);

    // needs_rctr_zero: skip when 0 needed or reused same ptr with sufficient zeroed capacity.
    CHECK(!PrefillWorkspaceReusePolicy::needs_rctr_zero(0, false, 0));
    CHECK(PrefillWorkspaceReusePolicy::needs_rctr_zero(8, false, 8));
    CHECK(!PrefillWorkspaceReusePolicy::needs_rctr_zero(8, true, 8));
    CHECK(!PrefillWorkspaceReusePolicy::needs_rctr_zero(8, true, 16));
    CHECK(PrefillWorkspaceReusePolicy::needs_rctr_zero(12, true, 8));
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src_file = Path(tmpdir) / "test_ws_policy.cpp"
            bin_file = Path(tmpdir) / "test_ws_policy"
            src_file.write_text(harness, encoding="utf-8")
            comp = subprocess.run(
                [compiler, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                 f"-I{WORKSPACE_HPP.parent}", str(src_file), "-o", str(bin_file)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(comp.returncode, 0, f"C++ compile failed:\n{comp.stderr}")
            run = subprocess.run([str(bin_file)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, f"C++ test failed:\n{run.stderr}")

    def test_prefill_workspace_reuse_zero_fill_and_host_alloc_hygiene(self):
        pf = self.codes[PREFILL_INL]

        # RAII cache struct + release before growth (never doubles 16 GiB VRAM)
        self.assertIn("struct PrefillWorkspaceCache", pf)
        self.assertIn("PrefillWorkspaceCache pf_ws_cache_;", pf)
        self.assertIn("~PrefillWorkspaceCache()", pf)
        self.assertIn('env_flag_default_on("STRATA_MIX_PF_REUSE_WORKSPACE")', pf)
        self.assertIn('std::getenv("STRATA_MIX_PF_GPU_RETAIN_MIB")', pf)

        rel_pos = pf.index("pf_ws_cache_.release_gpu();")
        malloc_pos = pf.index('hipMalloc(&pf_gpu_arena, pf_gpu_bytes)')
        self.assertLess(rel_pos, malloc_pos, "Must release old smaller GPU arena before hipMalloc")

        # Dynamic ubatch headroom accounts for retained GPU arena
        self.assertIn("raw_headroom_b + pf_ws_cache_.gpu_cap", pf)

        # Bounded retention on exit for both host and GPU arenas
        self.assertEqual(pf.count("should_retain_after_prefill("), 2)

        # p_rctr zero-fill gated by policy
        self.assertIn("PrefillWorkspaceReusePolicy::rctr_elems_needed(", pf)
        self.assertIn("PrefillWorkspaceReusePolicy::needs_rctr_zero(", pf)
        self.assertIn("rctr_needed * sizeof(unsigned int)", pf)

        # PLE rows buffer reused from cache (no per-call vector allocation)
        self.assertNotIn("std::vector<uint32_t> h_ple_rows_buf[2];", pf)
        self.assertIn("auto& h_ple_rows_buf = pf_ws_cache_.ple_rows_buf;", pf)

        # Host-router scatter loop eliminates per-slot integer division
        self.assertNotIn("s / pf_top_k", pf)
        self.assertIn("h_gather_p[dst] = tok;", pf)

        # Exactly 1 hipStreamSynchronize ("pf final sync")
        syncs = re.findall(r"\bhipStreamSynchronize\s*\(", pf)
        self.assertEqual(len(syncs), 1, f"Expected exactly 1 hipStreamSynchronize in prefill, found {len(syncs)}")

    def test_init_stream_event_gdn_kv_ple_and_lora_hygiene(self):
        init = self.codes[INIT_INL]

        # Zero bare hipStreamCreate / hipEventCreate
        self.assertNotRegex(init, r"\bhipStreamCreate\s*\(", "init must use hipStreamCreateWithFlags(hipStreamNonBlocking)")
        self.assertNotRegex(init, r"\bhipEventCreate\s*\(", "init must use hipEventCreateWithFlags(hipEventDisableTiming)")
        self.assertIn('hipStreamCreateWithFlags(&stream, hipStreamNonBlocking)', init)
        self.assertIn('hipStreamCreateWithFlags(&stream2, hipStreamNonBlocking)', init)

        # GDN state init: single bulk hipMemsetAsync, zero redundant per-layer gdn_state_reset
        self.assertIn('hipMemsetAsync(d_gdn_state_buf, 0, g_stride * 30, stream)', init)
        self.assertNotIn("gdn_state_reset(", init, "init must not redundantly call gdn_state_reset after bulk memset")

        # Coalesced hybrid KV VRAM & pinned RAM slabs
        self.assertIn("uint8_t* kv_vram_slab = nullptr;", init)
        self.assertIn("uint8_t* kv_ram_dev_slab = nullptr;", init)
        self.assertIn("static_cast<size_t>(n_vram_alloc) * hot_layer_bytes", init)
        self.assertIn("static_cast<size_t>(n_ram_alloc) * cold_layer_bytes", init)

        # PLE device and pinned host allocations guarded by if (has_ple)
        self.assertRegex(
            init,
            r"if\s*\(\s*has_ple\s*\)\s*\{\s*alloc_f\(&d_ple_emb,",
            "d_ple_* allocations must be guarded by if (has_ple)",
        )
        self.assertRegex(
            init,
            r'if\s*\(\s*has_ple\s*\)\s*\{\s*check_hip\(hipHostMalloc\(&h_ple_pinned,',
            "h_ple_pinned allocation must be guarded by if (has_ple)",
        )

        # Async batched LoRA H2D uploads + vector reserve
        self.assertGreaterEqual(
            init.count("hipMemcpyAsync(dst, v.data(), nb, hipMemcpyHostToDevice, stream)"),
            2,
            "load_lora upload_u16 and upload_u8 must use hipMemcpyAsync on stream",
        )
        self.assertIn("lora_gpu_allocs.reserve(", init)

    def test_env_and_device_sync_hygiene_all_files(self):
        static_getenv_re = re.compile(r"\bstatic\s+const\b[^;]*\b(?:std::)?getenv\s*\(", re.DOTALL)
        raw_atoi_getenv_re = re.compile(r"\b(?:std::)?atoi\s*\(\s*(?:std::)?getenv\s*\(")
        dev_sync_re = re.compile(r"\b(?:hip|cuda)DeviceSynchronize\s*\(")
        for p, code in self.codes.items():
            self.assertNotRegex(code, static_getenv_re, f"{p.name}: forbidden static const getenv")
            self.assertNotRegex(code, raw_atoi_getenv_re, f"{p.name}: forbidden raw atoi(getenv)")
            self.assertNotRegex(code, dev_sync_re, f"{p.name}: forbidden DeviceSynchronize")


if __name__ == "__main__":
    unittest.main()
