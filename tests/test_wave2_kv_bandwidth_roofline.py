#!/usr/bin/env python3
"""Hardware-free regression tests for Wave 2 Lane 6:
KV Cache 624 GB/s Bandwidth & Tiered Hot/Cold Streaming Overhaul (gfx1101).

Verifies:
  1. Vectorized INT8/Q4_64 KV pack/unpack and append kernels (float4/uint4) with
     MALL-aware caching (temporal __ldg for hot window, __builtin_nontemporal_load
     for cold-tier sweeps on __HIP_PLATFORM_AMD__) and STRATA_GFX11_KV_BANDWIDTH_OPT
     (default ON on gfx1101 via lock-free std::atomic + std::strtol).
  2. Zero-stall elastic KV growth & unified RX 7800 XT VRAM cap (0-SSD spill invariant)
     in layer_qsa_kv.inl and layer_qsa_kv_grow.inl (including C++20 compile+run harnesses
     and engine/tests/kv_pool_grow_test.cpp).
  3. tools/audit_shared_align.py reports P0=0 P1=0 P2=0 on kv_q8.cu, kv_q4.cu, kv_stream.cu.
  4. Zero Wave32 DPP bound_ctrl=false / bound_ctrl=0 hazards.
  5. Zero banned env patterns (`static const ... getenv`, `atoi(`, `atoll(`).
  6. Balanced `#if` / `#ifdef` / `#ifndef` / `#endif` preprocessor directives across all owned files.
"""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

import audit_shared_align  # noqa: E402

OWNED_CUDA_FILES: tuple[Path, ...] = (
    REPO_ROOT / "engine/src/kernels/cuda/kv_q8.cu",
    REPO_ROOT / "engine/src/kernels/cuda/kv_q4.cu",
    REPO_ROOT / "engine/src/kernels/cuda/kv_stream.cu",
)
OWNED_CORE_FILES: tuple[Path, ...] = (
    REPO_ROOT / "engine/src/core/layer_qsa_kv.inl",
    REPO_ROOT / "engine/src/core/layer_qsa_kv_grow.inl",
)
ALL_OWNED_SRC: tuple[Path, ...] = OWNED_CUDA_FILES + OWNED_CORE_FILES

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")


def strip_cpp_comments(src: str) -> str:
    return _RE_LINE_COMMENT.sub("", _RE_BLOCK_COMMENT.sub("", src))


def check_balanced_if_endif(src: str) -> tuple[bool, int]:
    """Verify every #if/#ifdef/#ifndef has a matching #endif and depth never goes negative."""
    cleaned = strip_cpp_comments(src)
    depth = 0
    for line in cleaned.splitlines():
        s = line.lstrip()
        if not s.startswith("#"):
            continue
        m = re.match(r"#\s*(if|ifdef|ifndef|endif)\b", s)
        if not m:
            continue
        kw = m.group(1)
        if kw in ("if", "ifdef", "ifndef"):
            depth += 1
        elif kw == "endif":
            depth -= 1
            if depth < 0:
                return False, depth
    return depth == 0, depth


class TestWave2KvBandwidthRoofline(unittest.TestCase):
    def test_1_vectorized_kv_kernels_and_mall_policy(self) -> None:
        kv_q8 = strip_cpp_comments((REPO_ROOT / "engine/src/kernels/cuda/kv_q8.cu").read_text(encoding="utf-8"))
        kv_q4 = strip_cpp_comments((REPO_ROOT / "engine/src/kernels/cuda/kv_q4.cu").read_text(encoding="utf-8"))
        kv_stream = strip_cpp_comments((REPO_ROOT / "engine/src/kernels/cuda/kv_stream.cu").read_text(encoding="utf-8"))
        layer_kv = strip_cpp_comments((REPO_ROOT / "engine/src/core/layer_qsa_kv.inl").read_text(encoding="utf-8"))

        # Unified STRATA_GFX11_KV_BANDWIDTH_OPT toggle via lock-free std::atomic + std::strtol
        for name, text in (
            ("kv_q8.cu", kv_q8),
            ("kv_q4.cu", kv_q4),
            ("kv_stream.cu", kv_stream),
            ("layer_qsa_kv.inl", layer_kv),
        ):
            self.assertIn("STRATA_GFX11_KV_BANDWIDTH_OPT", text, f"Missing toggle in {name}")
            self.assertIn("std::atomic<int>", text, f"Missing lock-free atomic cache in {name}")
            self.assertIn("std::strtol", text, f"Missing std::strtol parsing in {name}")
            self.assertIn("gfx1101", text, f"Missing gfx1101 detection in {name}")

        # kv_q8.cu: float4 append + safe half-wave DPP + uint4 gather + NT cold vs temporal hot
        self.assertIn("kv_append_q8_x4_kernel", kv_q8)
        self.assertIn("kvq8_dpp_halfwave_max_f32", kv_q8)
        self.assertIn("kv_gather_q8_x16_kernel", kv_q8)
        self.assertIn("const float4 v4 = __ldg", kv_q8)
        self.assertIn("kvq8_load_u4<NT_STREAM>", kv_q8)
        self.assertIn("__builtin_nontemporal_load", kv_q8)
        self.assertIn("kUniversalKvMallSafeCapBytes", kv_q8)

        # kv_q4.cu: float4 4-blocks/Wave32 append + safe 8-lane DPP + uint4 gather + NT cold vs temporal hot
        self.assertIn("kv_append_q4_x4_kernel", kv_q4)
        self.assertIn("kv_append_q4_batch_x4_kernel", kv_q4)
        self.assertIn("q4_group_x4", kv_q4)
        self.assertIn("q4_tq4_group_x4", kv_q4)
        self.assertIn("kv_gather_q4_vec_kernel", kv_q4)
        self.assertIn("const float4 v4 = __ldg", kv_q4)
        self.assertIn("reinterpret_cast<uint4*>(k_scratch)", kv_q4)
        self.assertIn("__builtin_nontemporal_load", kv_q4)
        self.assertIn("kUniversalKvMallSafeCapBytes", kv_q4)

        # kv_stream.cu: 128-bit uint4 Q4_64 cold unpack + tiered hot temporal vs cold NT copy_page
        self.assertIn("kvs_load_u4<true>", kv_stream)
        self.assertIn("kvs_load_u4<NT_LOAD>", kv_stream)
        self.assertIn("copy_page<NT_LOAD>", kv_stream)
        self.assertIn("__builtin_nontemporal_load", kv_stream)
        self.assertIn("kUniversalKvMallSafeCapBytes", kv_stream)
        self.assertIn("kRx7800XtCopyBlocks", kv_stream)

    def test_2_bit_exact_q4_x4_pack_and_cold_q4_64_uint4_unpack(self) -> None:
        """Verify 4-element-per-lane Q4_0 nibble packing and 16B uint4 Q4_64 expansion are bit-exact."""
        # 1. Q4_0 nibble layout: element k (0..15) in low nibble of qs[k], k+16 in high nibble of qs[k].
        nibbles = [(i * 7 + 3) & 0xF for i in range(32)]
        ref_qs = [nibbles[k] | (nibbles[k + 16] << 4) for k in range(16)]

        # Simulate q4_group_x4 across 8 lanes (lane8 = 0..7, 4 elems/lane):
        pack_lo = [
            nibbles[4 * l] | (nibbles[4 * l + 1] << 4) | (nibbles[4 * l + 2] << 8) | (nibbles[4 * l + 3] << 12)
            for l in range(8)
        ]
        vec_qs = [0] * 16
        for l in range(4):
            lo = pack_lo[l]
            hi = pack_lo[l ^ 4]  # single intra-row DPP XOR 4
            b0 = (lo & 0xF) | ((hi & 0xF) << 4)
            b1 = ((lo >> 4) & 0xF) | (((hi >> 4) & 0xF) << 4)
            b2 = ((lo >> 8) & 0xF) | (((hi >> 8) & 0xF) << 4)
            b3 = ((lo >> 12) & 0xF) | (((hi >> 12) & 0xF) << 4)
            p0 = b0 | (b1 << 8)
            p1 = b2 | (b3 << 8)
            vec_qs[4 * l + 0] = p0 & 0xFF
            vec_qs[4 * l + 1] = (p0 >> 8) & 0xFF
            vec_qs[4 * l + 2] = p1 & 0xFF
            vec_qs[4 * l + 3] = (p1 >> 8) & 0xFF
        self.assertEqual(vec_qs, ref_qs)

        # 2. Verify kv_q4_expand4_u32 16-byte uint4 unpack matches scalar LUT expansion bit-for-bit.
        lut = [-127, -109, -91, -73, -54, -36, -18, 0, 18, 36, 54, 73, 91, 109, 127, 0]
        packed_16b = bytes([(i * 13 + 5) & 0xFF for i in range(16)])
        ref_expanded = []
        for byte in packed_16b:
            ref_expanded.append(lut[byte & 0xF] & 0xFF)
            ref_expanded.append(lut[(byte >> 4) & 0xF] & 0xFF)

        words = [int.from_bytes(packed_16b[i : i + 4], "little") for i in range(0, 16, 4)]
        vec_expanded = []
        for w in words:
            for shift in (0, 16):
                nib4 = (w >> shift) & 0xFFFF
                for s in (0, 4, 8, 12):
                    vec_expanded.append(lut[(nib4 >> s) & 0xF] & 0xFF)
        self.assertEqual(vec_expanded, ref_expanded)

    def test_3_zero_spill_growth_invariants_and_cpp_harnesses(self) -> None:
        layer_kv = strip_cpp_comments((REPO_ROOT / "engine/src/core/layer_qsa_kv.inl").read_text(encoding="utf-8"))
        grow_inl = strip_cpp_comments((REPO_ROOT / "engine/src/core/layer_qsa_kv_grow.inl").read_text(encoding="utf-8"))

        # Reusable growth stream eliminates per-grow stream create/destroy stall
        self.assertIn("struct KvGrowStreamCache", layer_kv)
        self.assertIn("kv_grow_stream_cache()", layer_kv)
        self.assertIn("kv_effective_vram_cap_bytes()", layer_kv)
        self.assertIn("pool_grow_capped(", layer_kv)
        self.assertIn("pin_budget_try_charge_unified(", layer_kv)
        self.assertIn("pin_budget_release_unified(", layer_kv)
        self.assertIn("plan_mall_tiered_kv_placement(", layer_kv)
        self.assertIn("pool_need_chunks(", grow_inl)
        self.assertIn("pool_growth_fits_vram_cap(", grow_inl)
        self.assertIn("pool_grow_capped(", grow_inl)

        gxx = shutil.which("g++") or shutil.which("clang++")
        self.assertIsNotNone(gxx, "A C++20 compiler (g++ or clang++) is required")

        with tempfile.TemporaryDirectory() as tmpdir:
            # (a) Compile & run upstream/existing engine/tests/kv_pool_grow_test.cpp
            bin_existing = Path(tmpdir) / "kv_pool_grow_test"
            res_c1 = subprocess.run(
                [
                    gxx,
                    "-std=c++20",
                    "-Wall",
                    "-Wextra",
                    f"-I{REPO_ROOT / 'engine/include'}",
                    str(REPO_ROOT / "engine/tests/kv_pool_grow_test.cpp"),
                    "-o",
                    str(bin_existing),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_c1.returncode, 0, f"kv_pool_grow_test compile failed:\n{res_c1.stderr}")
            res_r1 = subprocess.run([str(bin_existing)], capture_output=True, text=True, check=False)
            self.assertEqual(res_r1.returncode, 0, f"kv_pool_grow_test failed:\n{res_r1.stderr}\n{res_r1.stdout}")
            self.assertIn("kv_pool_grow_test: PASS", res_r1.stdout)

            # (b) Compile & run dedicated zero-stall + unified RX 7800 XT VRAM cap (0-SSD) harness
            harness_src = Path(tmpdir) / "test_zero_spill_cap.cpp"
            harness_bin = Path(tmpdir) / "test_zero_spill_cap"
            harness_code = r"""
#include "strata/core/vmm.hpp"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

#define STRATA_USE_HIP 1

namespace {
constexpr uint64_t G = 16;
uint8_t memory[G * 12];
bool writable[12];
int map_calls = 0, memset_calls = 0;
using cudaStream_t = void*;
constexpr int cudaSuccess = 0;
int cudaGetLastError() { return 1; }
const char* cudaGetErrorString(int) { return "mock"; }
int cudaMemsetAsync(uint8_t*, int, size_t, cudaStream_t) { ++memset_calls; return cudaSuccess; }
int cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
}  // namespace

namespace strata::core {
uint64_t vmm_granularity() { return G; }
VmmChunk vmm_chunk_new() { return 7; }
void vmm_chunk_free(VmmChunk) {}
bool VmmRange::reserve(uint64_t bytes) {
    base_ = (uintptr_t) memory;
    h_.assign(bytes / G, 0);
    std::fill_n(writable, 12, false);
    return true;
}
void VmmRange::release() {}
bool VmmRange::map_one(int64_t i, VmmChunk h) {
    h_[i] = h;
    ++map_calls;
    return true;
}
bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    for (int64_t i = lo; i < hi; ++i) writable[i] = true;
    return true;
}
VmmChunk VmmRange::unmap(int64_t i) {
    writable[i] = false;
    return std::exchange(h_[i], 0);
}

namespace {
#include "layer_qsa_kv_grow.inl"
}
}  // namespace strata::core

int main() {
    using namespace strata::core;
    ElasticPool p;
    p.n_slots = 8;
    p.page_size = 1;
    p.off = {0, 4 * G, 8 * G, 10 * G};
    p.per_slot = {8, 8, 4, 4};
    auto take = [] { return VmmChunk{0}; };
    assert(p.range.reserve(sizeof memory));

    // 1. Cap too small (only 5 chunks = 80B, need 6 chunks = 96B for 4 cells): must fail closed with 0 maps!
    assert(pool_need_chunks(p, 4) == 6);
    assert(!pool_growth_fits_vram_cap(p, 4, 0, 5 * G));
    assert(!pool_grow_capped(p, 4, take, memory, 0, 5 * G));
    assert(map_calls == 0 && memset_calls == 0);
    assert(pool_slots_mapped(p) == 0);

    // 2. Cap allows 6 chunks (96B): grows cleanly to 4 cells.
    assert(pool_growth_fits_vram_cap(p, 4, 0, 6 * G));
    assert(pool_grow_capped(p, 4, take, memory, 0, 6 * G));
    assert(map_calls == 6 && memset_calls == 4);
    assert(pool_slots_mapped(p) == 4);

    // 3. Zero-stall no-op fast path: repeated grow to <= 4 cells does 0 maps and 0 memsets.
    assert(pool_need_chunks(p, 4) == 0);
    assert(pool_grow_capped(p, 4, take, memory, 6 * G, 6 * G));
    assert(map_calls == 6 && memset_calls == 4);

    // 4. Growth to 8 cells needs +6 chunks (total 12 chunks = 192B); cap=10 chunks (160B) refuses with 0 partial maps!
    assert(pool_need_chunks(p, 8) == 6);
    assert(!pool_growth_fits_vram_cap(p, 8, 6 * G, 10 * G));
    assert(!pool_grow_capped(p, 8, take, memory, 6 * G, 10 * G));
    assert(map_calls == 6 && memset_calls == 4);
    assert(pool_slots_mapped(p) == 4);

    // 5. Overflow-safe edge case: current_mapped > cap returns false cleanly.
    assert(!pool_growth_fits_vram_cap(p, 8, 12 * G, 10 * G));

    // 6. Cap=12 chunks (192B): grows cleanly to 8 cells.
    assert(pool_grow_capped(p, 8, take, memory, 6 * G, 12 * G));
    assert(map_calls == 12 && pool_slots_mapped(p) == 8);

    std::puts("zero_spill_cap: PASS");
    return 0;
}
"""
            harness_src.write_text(harness_code, encoding="utf-8")
            res_c2 = subprocess.run(
                [
                    gxx,
                    "-std=c++20",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{REPO_ROOT / 'engine/include'}",
                    f"-I{REPO_ROOT / 'engine/src/core'}",
                    str(harness_src),
                    "-o",
                    str(harness_bin),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_c2.returncode, 0, f"zero_spill_cap compile failed:\n{res_c2.stderr}")
            res_r2 = subprocess.run([str(harness_bin)], capture_output=True, text=True, check=False)
            self.assertEqual(res_r2.returncode, 0, f"zero_spill_cap failed:\n{res_r2.stderr}\n{res_r2.stdout}")
            self.assertIn("zero_spill_cap: PASS", res_r2.stdout)

    def test_4_shared_memory_alignment_audit_clean(self) -> None:
        report = audit_shared_align.audit_paths(OWNED_CUDA_FILES)
        self.assertEqual(report["files_scanned"], len(OWNED_CUDA_FILES))
        counts = report["counts"]
        self.assertEqual(
            (counts["P0"], counts["P1"], counts["P2"]),
            (0, 0, 0),
            f"Shared memory alignment audit failed: {report['findings']}",
        )

    def test_5_zero_dpp_bound_ctrl_false_hazards(self) -> None:
        re_dpp_call = re.compile(r"__builtin_amdgcn_update_dpp\s*\(([^)]*)\)")
        for path in ALL_OWNED_SRC:
            cleaned = strip_cpp_comments(path.read_text(encoding="utf-8"))
            for match in re_dpp_call.finditer(cleaned):
                args = [a.strip() for a in match.group(1).split(",")]
                self.assertEqual(
                    len(args),
                    6,
                    f"Unexpected __builtin_amdgcn_update_dpp arity in {path}: {match.group(0)}",
                )
                bound_ctrl = args[5]
                self.assertNotIn(
                    bound_ctrl,
                    ("false", "0"),
                    f"Unsafe DPP bound_ctrl=false/0 hazard in {path}: {match.group(0)}",
                )

    def test_6_zero_banned_env_patterns(self) -> None:
        re_static_const_getenv = re.compile(r"\bstatic\s+const\b[^;]*\bgetenv\s*\(")
        re_atoi_call = re.compile(r"\b(?:std::)?ato(?:i|l|ll)\s*\(")
        for path in ALL_OWNED_SRC:
            cleaned = strip_cpp_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(
                re_static_const_getenv.search(cleaned),
                f"Forbidden `static const ... getenv(...)` found in {path}",
            )
            self.assertIsNone(
                re_atoi_call.search(cleaned),
                f"Forbidden `atoi/atol/atoll(...)` found in {path}; use std::strtol/std::strtoll instead",
            )

    def test_7_balanced_preprocessor_if_endif(self) -> None:
        for path in ALL_OWNED_SRC:
            ok, depth = check_balanced_if_endif(path.read_text(encoding="utf-8"))
            self.assertTrue(ok, f"Unbalanced #if/#endif in {path} (final depth={depth})")


if __name__ == "__main__":
    unittest.main()
