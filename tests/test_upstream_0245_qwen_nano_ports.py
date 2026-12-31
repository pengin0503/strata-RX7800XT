#!/usr/bin/env python3
"""Targeted offline host tests for upstream v0.2.45 Qwen4/Nano ports.

Covered:
  * #11025 Qwen4 HIP layer-split residency stream fix (res_put lambda in
    engine/src/program/generate.cpp): extracted verbatim and compiled against
    a small fake CUDA/HIP runtime to check per-device non-blocking lanes,
    portable page-locked mirrors, growth, fallback and error propagation.
  * #11641 tight-HIP Q8_0 in-place auto-selection policy
    (native_dense_q8_tight_hip_inplace in engine/include/strata/core/native_dense.hpp)
    and its live wiring in engine/src/core/native_dense.cpp.
  * Nano --kv-resident / --kv-grow support: pure planner and growable
    GPU hot-cache ring in nemochonk_hisparse_host_kv.hpp, plus CLI/config wiring.
"""

from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
GENERATE_CPP = REPO_ROOT / "engine" / "src" / "program" / "generate.cpp"
NATIVE_DENSE_HPP = REPO_ROOT / "engine" / "include" / "strata" / "core" / "native_dense.hpp"
NATIVE_DENSE_CPP = REPO_ROOT / "engine" / "src" / "core" / "native_dense.cpp"


def _extract_res_put_lambda() -> str:
    src = GENERATE_CPP.read_text(encoding="utf-8")
    match = re.search(r"\bauto\s+res_put\s*=\s*\[[^\]]*\]\s*\(int32_t\s*\*\s*dst\)\s*->\s*cudaError_t\s*\{", src)
    if match is None:
        raise AssertionError("res_put lambda not found in generate.cpp")
    start, brace = match.start(), match.end() - 1
    depth = 0
    for i in range(brace, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                # include trailing ';'
                end = src.find(";", i)
                if end < 0:
                    raise AssertionError("res_put lambda is not terminated by ';'")
                return src[start : end + 1]
    raise AssertionError("res_put lambda braces are unbalanced")


FAKE_HIP_HEADER = r"""
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <map>
#include <vector>
#include <cassert>

using cudaError_t = int;
using cudaStream_t = struct FakeStream*;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorInvalidValue = 1;
constexpr cudaError_t cudaErrorMemoryAllocation = 2;
constexpr cudaError_t cudaErrorLaunchFailure = 3;
constexpr unsigned cudaStreamNonBlocking = 1u;
constexpr unsigned cudaHostAllocPortable = 2u;
constexpr int cudaMemcpyHostToDevice = 1;

struct FakeStream { int flags = 0; int dev = 0; int id = 0; };

struct FakeState {
    int device = 0;
    bool fail_get_device = false;
    bool fail_stream_create = false;
    bool fail_host_alloc = false;
    bool fail_async = false;
    bool fail_sync = false;
    bool fail_plain = false;
    int device_queries = 0;
    int create_calls = 0;
    int host_alloc_calls = 0;
    int host_free_calls = 0;
    int async_calls = 0;
    int sync_calls = 0;
    int plain_calls = 0;
    int get_last_error_calls = 0;
    unsigned last_stream_flags = 0;
    unsigned last_host_flags = 0;
    std::vector<FakeStream*> streams;
    std::vector<void*> mirrors;
    std::vector<void*> freed_mirrors;
    cudaStream_t last_async_stream = nullptr;
    cudaStream_t last_sync_stream = nullptr;
    std::vector<int32_t> last_bytes;
};
static FakeState g_state;

extern "C" {
cudaError_t cudaGetDevice(int* dev) {
    ++g_state.device_queries;
    if (g_state.fail_get_device) return cudaErrorInvalidValue;
    *dev = g_state.device;
    return cudaSuccess;
}
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned flags) {
    ++g_state.create_calls;
    g_state.last_stream_flags = flags;
    if (g_state.fail_stream_create) { *s = nullptr; return cudaErrorInvalidValue; }
    auto* fs = new FakeStream();
    fs->flags = (int) flags;
    fs->dev = g_state.device;
    fs->id = (int) g_state.streams.size();
    g_state.streams.push_back(fs);
    *s = fs;
    return cudaSuccess;
}
cudaError_t cudaHostAlloc(void** p, size_t n, unsigned flags) {
    ++g_state.host_alloc_calls;
    g_state.last_host_flags = flags;
    if (g_state.fail_host_alloc) { *p = nullptr; return cudaErrorMemoryAllocation; }
    void* m = std::malloc(n == 0 ? 1 : n);
    assert(m != nullptr);
    g_state.mirrors.push_back(m);
    *p = m;
    return cudaSuccess;
}
cudaError_t cudaFreeHost(void* p) {
    ++g_state.host_free_calls;
    g_state.freed_mirrors.push_back(p);
    std::free(p);
    return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, int kind, cudaStream_t s) {
    ++g_state.async_calls;
    g_state.last_async_stream = s;
    (void) kind;
    if (g_state.fail_async) return cudaErrorInvalidValue;
    std::memcpy(dst, src, n);
    g_state.last_bytes.assign(static_cast<const int32_t*>(src), static_cast<const int32_t*>(src) + n / sizeof(int32_t));
    return cudaSuccess;
}
cudaError_t cudaStreamSynchronize(cudaStream_t s) {
    ++g_state.sync_calls;
    g_state.last_sync_stream = s;
    if (g_state.fail_sync) return cudaErrorLaunchFailure;
    return cudaSuccess;
}
cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, int kind) {
    ++g_state.plain_calls;
    (void) kind;
    if (g_state.fail_plain) return cudaErrorInvalidValue;
    std::memcpy(dst, src, n);
    g_state.last_bytes.assign(static_cast<const int32_t*>(src), static_cast<const int32_t*>(src) + n / sizeof(int32_t));
    return cudaSuccess;
}
cudaError_t cudaGetLastError() {
    ++g_state.get_last_error_calls;
    return cudaSuccess;
}
}
"""


def _run_res_put_scenario(scenario: str, hip_build: bool) -> None:
    gxx = shutil.which("g++")
    if gxx is None:
        raise unittest.SkipTest("g++ not available")
    lambda_text = _extract_res_put_lambda()
    if scenario == "hip_normal":
        body = r"""
        host_res = {4, 5, 6};
        g_state.device = 1;
        int32_t dst[3] = {0, 0, 0};
        cudaError_t e = res_put(dst);
        assert(e == cudaSuccess);
        assert(g_state.create_calls == 1 && g_state.last_stream_flags == cudaStreamNonBlocking);
        assert(g_state.host_alloc_calls == 1 && g_state.last_host_flags == cudaHostAllocPortable);
        assert(g_state.async_calls == 1 && g_state.plain_calls == 0);
        assert(g_state.last_async_stream != nullptr && g_state.last_async_stream->dev == 1);
        assert(g_state.last_async_stream->flags == (int) cudaStreamNonBlocking);
        assert(g_state.sync_calls == 1 && g_state.last_sync_stream == g_state.last_async_stream);
        assert(dst[0] == 4 && dst[1] == 5 && dst[2] == 6);
        """
    elif scenario == "hip_lane_growth":
        body = r"""
        host_res = {1, 2};
        g_state.device = 2;
        int32_t d1[2] = {0, 0};
        assert(res_put(d1) == cudaSuccess);
        FakeStream* s1 = g_state.last_async_stream;
        void* first_mirror = g_state.mirrors.back();
        assert(g_state.create_calls == 1 && g_state.host_alloc_calls == 1);
        host_res = {1, 2, 3, 4, 5};
        int32_t d2[5] = {0, 0, 0, 0, 0};
        assert(res_put(d2) == cudaSuccess);
        assert(g_state.create_calls == 1);                  // stream reused
        assert(g_state.last_async_stream == s1);
        assert(g_state.host_alloc_calls == 2);              // mirror grew
        assert(g_state.host_free_calls == 1 && g_state.freed_mirrors[0] == first_mirror);
        assert(d2[0] == 1 && d2[4] == 5);
        // A smaller update reuses the grown mirror without another alloc/free.
        host_res = {9, 8};
        int32_t d3[2] = {0, 0};
        assert(res_put(d3) == cudaSuccess);
        assert(g_state.host_alloc_calls == 2 && g_state.host_free_calls == 1);
        assert(d3[0] == 9 && d3[1] == 8);
        """
    elif scenario == "hip_devices":
        body = r"""
        host_res = {7, 8};
        g_state.device = 0;
        int32_t d0[2] = {0, 0};
        assert(res_put(d0) == cudaSuccess);
        FakeStream* s0 = g_state.last_async_stream;
        g_state.device = 1;
        int32_t d1[2] = {0, 0};
        assert(res_put(d1) == cudaSuccess);
        FakeStream* s1 = g_state.last_async_stream;
        assert(g_state.create_calls == 2 && g_state.host_alloc_calls == 2);
        assert(s0 != nullptr && s1 != nullptr && s0 != s1);
        assert(s0->dev == 0 && s1->dev == 1);
        g_state.device = 0;
        int32_t d0b[2] = {0, 0};
        assert(res_put(d0b) == cudaSuccess);
        assert(g_state.create_calls == 2 && g_state.host_alloc_calls == 2);
        assert(g_state.last_async_stream == s0);
        assert(d0[0] == 7 && d1[1] == 8 && d0b[0] == 7);
        """
    elif scenario == "hip_stream_fail_fallback":
        body = r"""
        host_res = {3, 4};
        g_state.fail_stream_create = true;
        int32_t dst[2] = {0, 0};
        assert(res_put(dst) == cudaSuccess);
        assert(g_state.async_calls == 0 && g_state.plain_calls == 1);
        assert(g_state.sync_calls == 1 && g_state.last_sync_stream == nullptr);
        assert(g_state.get_last_error_calls == 1);
        assert(dst[0] == 3 && dst[1] == 4);
        """
    elif scenario == "hip_hostalloc_fail_fallback":
        body = r"""
        host_res = {5, 6};
        g_state.fail_host_alloc = true;
        int32_t dst[2] = {0, 0};
        assert(res_put(dst) == cudaSuccess);
        assert(g_state.create_calls == 1);
        assert(g_state.async_calls == 0 && g_state.plain_calls == 1);
        assert(g_state.sync_calls == 1 && g_state.last_sync_stream == nullptr);
        assert(dst[0] == 5 && dst[1] == 6);
        """
    elif scenario == "hip_device_fail_fallback":
        body = r"""
        host_res = {11, 12};
        g_state.fail_get_device = true;
        int32_t dst[2] = {0, 0};
        assert(res_put(dst) == cudaSuccess);
        assert(g_state.create_calls == 0 && g_state.host_alloc_calls == 0);
        assert(g_state.async_calls == 0 && g_state.plain_calls == 1);
        assert(dst[0] == 11 && dst[1] == 12);
        """
    elif scenario == "hip_async_fail":
        body = r"""
        host_res = {1, 2};
        g_state.fail_async = true;
        int32_t dst[2] = {0, 0};
        assert(res_put(dst) == cudaErrorInvalidValue);
        assert(g_state.async_calls == 1 && g_state.sync_calls == 0 && g_state.plain_calls == 0);
        """
    elif scenario == "hip_sync_fail":
        body = r"""
        host_res = {1, 2};
        g_state.fail_sync = true;
        int32_t dst[2] = {0, 0};
        assert(res_put(dst) == cudaErrorLaunchFailure);
        assert(g_state.async_calls == 1 && g_state.sync_calls == 1 && g_state.plain_calls == 0);
        """
    elif scenario == "hip_plain_fail":
        body = r"""
        host_res = {1, 2};
        g_state.fail_stream_create = true;
        g_state.fail_plain = true;
        int32_t dst[2] = {0, 0};
        assert(res_put(dst) == cudaErrorInvalidValue);
        assert(g_state.plain_calls == 1 && g_state.sync_calls == 0);
        """
    elif scenario == "hip_solo":
        body = r"""
        host_res = {21, 22, 23};
        int32_t dst[3] = {};
        assert(res_put(dst) == cudaSuccess);
        assert(dst[0] == 21 && dst[1] == 22 && dst[2] == 23);
        assert(g_state.sync_calls == 1 && g_state.last_sync_stream == nullptr);
        g_state.fail_sync = true;
        assert(res_put(dst) == cudaErrorLaunchFailure);
        g_state.fail_plain = true;
        assert(res_put(dst) == cudaErrorInvalidValue);
        assert(g_state.plain_calls == 3 && g_state.sync_calls == 2);
        assert(g_state.device_queries == 0 && g_state.create_calls == 0 && g_state.host_alloc_calls == 0);
        assert(g_state.async_calls == 0 && g_state.get_last_error_calls == 0);
        """
    elif scenario == "non_hip":
        body = r"""
        host_res = {21, 22, 23};
        int32_t dst[3] = {0, 0, 0};
        assert(res_put(dst) == cudaSuccess);
        assert(g_state.create_calls == 0 && g_state.host_alloc_calls == 0);
        assert(g_state.async_calls == 0 && g_state.plain_calls == 1);
        assert(g_state.sync_calls == 1 && g_state.last_sync_stream == nullptr);
        assert(dst[0] == 21 && dst[2] == 23);
        g_state.fail_plain = true;
        assert(res_put(dst) == cudaErrorInvalidValue);
        assert(g_state.sync_calls == 1);
        """
    elif scenario == "non_hip_fail":
        body = r"""
        host_res = {1};
        int32_t dst[1] = {0};
        g_state.fail_plain = true;
        assert(res_put(dst) == cudaErrorInvalidValue);
        assert(g_state.plain_calls == 1 && g_state.sync_calls == 0);
        """
    else:
        raise ValueError(scenario)

    # lambda_text uses host_res from main; inject after g_state and before main body via wrapper
    program = FAKE_HIP_HEADER + r"""
int run_case() {
    std::vector<int32_t> host_res;
    const bool solo_res_default = """ + ("true" if scenario == "hip_solo" else "false") + ";\n" + lambda_text + "\n" + body + "\n    return 0;\n}\nint main(){ return run_case(); }\n"

    with tempfile.TemporaryDirectory() as td:
        src = pathlib.Path(td) / "case.cpp"
        exe = pathlib.Path(td) / "case"
        src.write_text(program, encoding="utf-8")
        cmd = [gxx, "-std=c++17", "-O2", "-Wall", "-Wextra", str(src), "-o", str(exe)]
        if hip_build:
            cmd.append("-DSTRATA_USE_HIP")
        cp = subprocess.run(cmd, capture_output=True, text=True)
        if cp.returncode != 0:
            raise AssertionError(f"compile failed ({scenario}, hip={hip_build}):\n{cp.stdout}\n{cp.stderr}")
        rp = subprocess.run([str(exe)], capture_output=True, text=True)
        if rp.returncode != 0:
            raise AssertionError(f"run failed ({scenario}, hip={hip_build}):\n{rp.stdout}\n{rp.stderr}")


class Upstream0245QwenNanoPortsTest(unittest.TestCase):
    def test_res_put_11025_hip(self):
        for sc in (
            "hip_normal",
            "hip_solo",
            "hip_lane_growth",
            "hip_devices",
            "hip_stream_fail_fallback",
            "hip_hostalloc_fail_fallback",
            "hip_device_fail_fallback",
            "hip_async_fail",
            "hip_sync_fail",
            "hip_plain_fail",
        ):
            with self.subTest(scenario=sc):
                _run_res_put_scenario(sc, hip_build=True)

    def test_res_put_11025_non_hip(self):
        for sc in ("non_hip", "non_hip_fail"):
            with self.subTest(scenario=sc):
                _run_res_put_scenario(sc, hip_build=False)

    def test_res_put_markers_and_no_plain_legacy_on_hip(self):
        src = GENERATE_CPP.read_text(encoding="utf-8")
        lam = _extract_res_put_lambda()
        self.assertIn("#11025", src)
        self.assertIn("cudaStreamCreateWithFlags", lam)
        self.assertIn("cudaStreamNonBlocking", lam)
        self.assertIn("cudaHostAllocPortable", lam)
        self.assertIn("cudaMemcpyAsync", lam)
        self.assertIn("static std::map<int, Lane> lanes", lam)

    def test_native_dense_q8_tight_hip_policy_11641(self):
        gxx = shutil.which("g++")
        if gxx is None:
            self.skipTest("g++ not available")
        harness = r"""
#include "strata/core/native_dense.hpp"
#include <cassert>
#include <cstdint>
using strata::core::native_dense_q8_tight_hip_inplace;
int main() {
    constexpr uint64_t GiB = 1ull << 30;
    assert(!native_dense_q8_tight_hip_inplace(false, nullptr, 16 * GiB, true));   // not HIP
    assert(!native_dense_q8_tight_hip_inplace(true, nullptr, 16 * GiB, false));   // packed off
    assert(native_dense_q8_tight_hip_inplace(true, nullptr, 16 * GiB, true));
    assert(native_dense_q8_tight_hip_inplace(true, "1", 16 * GiB, true));
    assert(native_dense_q8_tight_hip_inplace(true, "", 16 * GiB, true));
    assert(!native_dense_q8_tight_hip_inplace(true, "0", 16 * GiB, true));        // opt out
    assert(!native_dense_q8_tight_hip_inplace(true, "00", 16 * GiB, true));       // starts with 0
    assert(native_dense_q8_tight_hip_inplace(true, "false", 16 * GiB, true));
    assert(!native_dense_q8_tight_hip_inplace(true, nullptr, 0, true));
    assert(native_dense_q8_tight_hip_inplace(true, nullptr, 20 * GiB, true));     // boundary inclusive
    assert(!native_dense_q8_tight_hip_inplace(true, nullptr, 20 * GiB + 1, true));
    assert(native_dense_q8_tight_hip_inplace(true, nullptr, 8 * GiB, true));
    assert(!native_dense_q8_tight_hip_inplace(true, nullptr, 24 * GiB, true));
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "nd.cpp"
            exe = pathlib.Path(td) / "nd"
            src.write_text(harness, encoding="utf-8")
            cp = subprocess.run(
                [gxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-I",
                 str(REPO_ROOT / "engine" / "include"), str(src), "-o", str(exe)],
                capture_output=True, text=True)
            self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
            rp = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(rp.returncode, 0, rp.stdout + rp.stderr)

        cpp = NATIVE_DENSE_CPP.read_text(encoding="utf-8")
        # Live wiring: both pricing and upload use the helper; env opt-out and Q8_PACKED gate preserved.
        self.assertIn("q8_tight_hip_auto_inplace", cpp)
        self.assertGreaterEqual(cpp.count("q8_tight_hip_auto_inplace("), 3)
        self.assertIn('std::getenv("STRATA_Q8_INPLACE")', cpp)
        self.assertIn("native_q8_0_inplace_enabled()", cpp)
        self.assertIn("native_q8_0_packed_enabled()", cpp)
        self.assertIn("#11641", cpp)

    def test_nano_kv_resident_grow_support(self):
        gxx = shutil.which("g++")
        if gxx is None:
            self.skipTest("g++ not available")
        harness = r"""
#include "nemochonk_hisparse_host_kv.hpp"
#include <cassert>
#include <cstring>
using namespace strata::nemochonk;
int main() {
    auto def = plan_nano_kv_resident_grow(-1, -1, 131072U);
    assert(!def.host_kv_enabled && !def.kv_grow && def.gpu_hot_cache_rows == 4096U);
    auto off = plan_nano_kv_resident_grow(0, 1, 131072U);
    assert(!off.host_kv_enabled && !off.kv_grow);
    auto r = plan_nano_kv_resident_grow(32768, -1, 131072U);
    assert(r.host_kv_enabled && !r.kv_grow && r.gpu_hot_cache_rows == 32768U);
    auto rmin = plan_nano_kv_resident_grow(100, -1, 131072U);
    assert(rmin.host_kv_enabled && rmin.gpu_hot_cache_rows == kNanoKvResidentMinCells);
    auto rround = plan_nano_kv_resident_grow(4097, -1, 131072U);
    assert(rround.host_kv_enabled && rround.gpu_hot_cache_rows == 4352U);
    auto rctx = plan_nano_kv_resident_grow(131072, -1, 131072U);
    assert(!rctx.host_kv_enabled);
    auto grow = plan_nano_kv_resident_grow(-1, 1, 131072U);
    assert(grow.host_kv_enabled && grow.kv_grow && grow.gpu_hot_cache_rows == 4096U);
    auto nogrow = plan_nano_kv_resident_grow(-1, 0, 131072U, 2048U);
    assert(nogrow.host_kv_enabled && !nogrow.kv_grow && nogrow.gpu_hot_cache_rows == 2048U);
    auto combo = plan_nano_kv_resident_grow(16384, 1, 131072U);
    assert(combo.host_kv_enabled && combo.kv_grow && combo.gpu_hot_cache_rows == 16384U);

    HiSparsePoolConfig cfg{};
    cfg.sparse_block_tokens = 256U;
    cfg.indexer_page_tokens = 64U;
    cfg.top_k = 16U;
    cfg.local_window_tokens = 8U;
    cfg.gpu_hot_cache_rows = 16U;
    cfg.max_gpu_hot_cache_rows = 64U;
    cfg.kv_dtype = HiSparseKvDtype::Fp8E4M3;
    cfg.max_host_ram_bytes = 64ULL * kMiB;
    cfg.max_gpu_vram_bytes = 64ULL * 528ULL * 8ULL;
    cfg.allocate_backing_storage = true;
    cfg.kv_grow = true;
    HiSparseHostKvPool pool(cfg);
    assert(pool.is_valid());
    const size_t row_sz = static_cast<size_t>(pool.row_bytes_all_layers());
    assert(pool.gpu_hot_cache_bytes() == 16ULL * row_sz);
    std::vector<uint8_t> row(row_sz);
    for (uint32_t tok = 0U; tok < 20U; ++tok) {
        std::fill(row.begin(), row.end(), static_cast<uint8_t>(tok));
        std::memcpy(row.data(), &tok, sizeof(tok));
        assert(pool.append_token_row(row, true));
    }
    assert(pool.gpu_hot_cache_bytes() == 32ULL * row_sz);  // 16 -> 32 doubling growth
    assert(pool.config().gpu_hot_cache_rows == 32U);
    for (uint32_t tok = 0U; tok < 20U; ++tok) assert(pool.is_token_in_gpu_hot(tok));
    for (uint32_t tok = 20U; tok < 80U; ++tok) {
        std::fill(row.begin(), row.end(), static_cast<uint8_t>(tok));
        assert(pool.append_token_row(row, true));
    }
    assert(pool.gpu_hot_cache_bytes() == 64ULL * row_sz);  // capped at 64
    assert(pool.config().gpu_hot_cache_rows == 64U);
    for (uint32_t tok = 72U; tok < 80U; ++tok) assert(pool.is_token_in_gpu_hot(tok));
    std::vector<uint32_t> rows;
    for (uint32_t tok = 0U; tok < 48U; ++tok) rows.push_back(tok);
    const HiSparseGatherPlan plan = attend_paged_hisparse(pool, rows, false);
    assert(plan.valid && plan.total_selected_rows == 48U);

    HiSparsePoolConfig fixed = cfg;
    fixed.kv_grow = false;
    HiSparseHostKvPool fixed_pool(fixed);
    assert(fixed_pool.is_valid());
    for (uint32_t tok = 0U; tok < 20U; ++tok) assert(fixed_pool.append_token_row(row, true));
    assert(fixed_pool.gpu_hot_cache_bytes() == 16ULL * row_sz);
    assert(!fixed_pool.is_token_in_gpu_hot(0U));
    assert(fixed_pool.is_token_in_gpu_hot(19U));

    HiSparsePoolConfig capped = cfg;
    capped.max_gpu_hot_cache_rows = 24U;
    HiSparseHostKvPool capped_pool(capped);
    assert(capped_pool.is_valid());
    for (uint32_t tok = 0U; tok < 30U; ++tok) assert(capped_pool.append_token_row(row, true));
    assert(capped_pool.gpu_hot_cache_bytes() == 24ULL * row_sz);
    assert(capped_pool.config().gpu_hot_cache_rows == 24U);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "hs.cpp"
            exe = pathlib.Path(td) / "hs"
            src.write_text(harness, encoding="utf-8")
            cp = subprocess.run(
                [gxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-I", str(REPO_ROOT / "engine" / "src" / "nemochonk"),
                 "-I", str(REPO_ROOT / "engine" / "include"), str(src), "-o", str(exe)],
                capture_output=True, text=True)
            self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
            rp = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(rp.returncode, 0, rp.stdout + rp.stderr)

        main_src = (REPO_ROOT / "engine" / "src" / "nemochonk" / "nemochonk_main.cpp").read_text(encoding="utf-8")
        self.assertIn('arg == "--kv-resident"', main_src)
        self.assertIn('arg == "--kv-grow"', main_src)
        self.assertIn('arg == "--no-kv-grow"', main_src)
        self.assertIn("plan_nano_kv_resident_grow", main_src)
        pipe_src = (REPO_ROOT / "engine" / "src" / "nemochonk" / "nemochonk_engine_pipeline.hpp").read_text(encoding="utf-8")
        self.assertIn("pcfg.kv_grow = cfg.kv_grow", pipe_src)
        self.assertIn("lcfg.hisparse_kv_grow = config_.kv_grow", pipe_src)
        loop_src = (REPO_ROOT / "engine" / "src" / "nemochonk" / "nemochonk_loop.cpp").read_text(encoding="utf-8")
        self.assertIn("hcfg.kv_grow = cfg.hisparse_kv_grow", loop_src)


if __name__ == "__main__":
    unittest.main()
