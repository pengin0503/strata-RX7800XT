#!/usr/bin/env python3
"""Consolidated adversarial regression & C++ runtime tests for engine/{core,platform,plan,artifact,program}."""

from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest
import glob
import os
from pathlib import Path


# --- Merged from test_adv_t01_engine_core.py ---

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


OWNED_DIRS = [
    REPO_ROOT / "engine/src/core",
    REPO_ROOT / "engine/src/platform",
    REPO_ROOT / "engine/src/plan",
    REPO_ROOT / "engine/src/artifact",
    REPO_ROOT / "engine/src/program",
]


def _iter_owned_cpp_files() -> list[pathlib.Path]:
    exts = {".cpp", ".hpp", ".inl", ".h", ".cc", ".cu"}
    out: list[pathlib.Path] = []
    for d in OWNED_DIRS:
        if d.is_dir():
            for p in sorted(d.rglob("*")):
                if p.is_file() and p.suffix in exts:
                    out.append(p)
    return out


class TestAdvT01EngineCoreInvariants(unittest.TestCase):
    def test_zero_static_getenv_and_raw_atoi_getenv(self) -> None:
        static_getenv_re = re.compile(r"\bstatic\b[^;{\n]*=[^;\n]*\b(?:std::)?getenv\s*\(")
        atoi_getenv_re = re.compile(r"\b(?:std::)?(?:atoi|atol|atoll|atof)\s*\(\s*(?:std::)?getenv\s*\(")
        violations: list[str] = []
        for path in _iter_owned_cpp_files():
            text = path.read_text(encoding="utf-8", errors="replace")
            for idx, line in enumerate(text.splitlines(), start=1):
                stripped = line.lstrip()
                if stripped.startswith("//") or stripped.startswith("*"):
                    continue
                if static_getenv_re.search(line):
                    violations.append(f"static getenv: {path.relative_to(REPO_ROOT)}:{idx}: {line.strip()}")
                if atoi_getenv_re.search(line):
                    violations.append(f"raw ato*(getenv): {path.relative_to(REPO_ROOT)}:{idx}: {line.strip()}")
        self.assertEqual(violations, [], "\n".join(violations))

    def test_verify_record_64bit_shift_and_overflow_safe_cap(self) -> None:
        src = (REPO_ROOT / "engine/src/core/verify_record.inl").read_text(encoding="utf-8")
        self.assertNotIn("1L << 40", src, "32-bit long shift UB on Windows LLP64 must not exist")
        self.assertIn("1ULL << 40", src)
        self.assertIn("b > cap_bytes - kept", src)
        self.assertNotIn("kept + b > cap_bytes", src)

    def test_wddm_reserve_and_vmm_mib_env_guards(self) -> None:
        pin_src = (REPO_ROOT / "engine/src/core/expert_source_pin_complement.inl").read_text(encoding="utf-8")
        self.assertIn("*r != '-'", pin_src)
        self.assertIn("errno = 0;", pin_src)
        self.assertIn("errno != ERANGE", pin_src)
        self.assertIn("kMaxMib", pin_src)

        vmm_src = (REPO_ROOT / "engine/src/core/vmm.cpp").read_text(encoding="utf-8")
        self.assertEqual(
            vmm_src.count("if (cap_env[0] < '0' || cap_env[0] > '9')"),
            2,
            "Both CUDA and HIP parse_mib_env_bytes must reject negative prefixes",
        )
        self.assertEqual(
            vmm_src.count("if (errno == 0 && endp != cap_env"),
            2,
            "Both CUDA and HIP parse_mib_env_bytes must verify errno == 0",
        )

    def test_dflash2_ring_no_raw_atoi(self) -> None:
        src = (REPO_ROOT / "engine/src/core/dflash2_ring.inl").read_text(encoding="utf-8")
        self.assertNotIn("std::atoi", src)
        self.assertIn("std::strtoll", src)
        self.assertIn("errno != ERANGE", src)

    def test_conversation_copy_no_raw_atol(self) -> None:
        src = (REPO_ROOT / "engine/src/core/conversation_copy.hpp").read_text(encoding="utf-8")
        self.assertNotIn("std::atol", src)
        self.assertGreaterEqual(src.count("std::strtol"), 2)
        self.assertGreaterEqual(src.count("errno != ERANGE"), 2)

    def test_conversation_disk_win32_64bit_fseek(self) -> None:
        src = (REPO_ROOT / "engine/src/core/conversation_disk.cpp").read_text(encoding="utf-8")
        self.assertIn("_fseeki64(fp_", src)
        self.assertIn("std::numeric_limits<__int64>::max", src)

    def test_direct_file_win32_wake_tag_not_dropped(self) -> None:
        src = (REPO_ROOT / "engine/src/platform/direct_file.cpp").read_text(encoding="utf-8")
        self.assertIn("if (entries[i].lpCompletionKey == kWakeKey) {", src)
        self.assertIn("else impl_->immediate.push_back(wake_c);", src)

    def test_verify_logits_dump_else_branch_mutex(self) -> None:
        src = (REPO_ROOT / "engine/src/core/verify.cpp").read_text(encoding="utf-8")
        pattern = re.compile(
            r"\}\s*else\s*\{\s*static\s+std::mutex\s+mutex;\s*const\s+std::lock_guard<std::mutex>\s+lock\(mutex\);\s*static\s+std::FILE\*\s+lf\s*=\s*std::fopen\(logits_path",
            re.MULTILINE,
        )
        self.assertIsNotNone(pattern.search(src), "STRATA_LOGITS_DUMP else branch must lock a static std::mutex")

    def test_generate_cpp_env_hygiene_and_overflow_fixes(self) -> None:
        src = (REPO_ROOT / "engine/src/program/generate.cpp").read_text(encoding="utf-8")
        self.assertIn("const uint64_t total_mib = static_cast<uint64_t>(cap_mib)", src)
        self.assertIn("const uint64_t max_mib = static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) >> 20;", src)
        self.assertIn("const int64_t pa_val = pa ? env_cfg::parse_i64(pa, 8700) : 8700;", src)
        self.assertIn("const size_t at = pa_val > 0 ? std::min<size_t>(profile.size(), static_cast<size_t>(pa_val)) : 0;", src)

        # Ensure no raw std::atol/atoll/atof remain on STRATA_* getenv variables
        env_raw_re = re.compile(r"STRATA_[A-Z0-9_]+.*std::(?:atoi|atol|atoll|atof)\(")
        matches = [
            f"L{idx}: {line.strip()}"
            for idx, line in enumerate(src.splitlines(), start=1)
            if env_raw_re.search(line)
        ]
        self.assertEqual(matches, [], "\n".join(matches))


class TestAdvT01HostCppRuntime(unittest.TestCase):
    def test_generate_env_config_adversarial_inputs(self) -> None:
        gxx = shutil.which("g++")
        if gxx is None:
            self.skipTest("g++ not available")

        cpp_code = r'''
#include "program/generate_env_config.hpp"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>

int main() {
    using namespace strata::program::env_cfg;

    // parse_int: valid, invalid, overflow clamping
    assert(parse_int(nullptr, 42) == 42);
    assert(parse_int("", 42) == 42);
    assert(parse_int("abc", 42) == 42);
    assert(parse_int("-7", 0) == -7);
    assert(parse_int("9999999999999999999999999999", 0) == (std::numeric_limits<int>::max)());
    assert(parse_int("-9999999999999999999999999999", 0) == (std::numeric_limits<int>::min)());

    // parse_i64: valid, invalid, negative
    assert(parse_i64(nullptr, 8700) == 8700);
    assert(parse_i64("", 8700) == 8700);
    assert(parse_i64("not_a_num", 8700) == 8700);
    assert(parse_i64("-1", 8700) == -1);
    assert(parse_i64("16384", 0) == 16384);

    // parse_double: rejects NaN/Inf, accepts comma-delimited prefix
    assert(parse_double(nullptr, 0.45) == 0.45);
    assert(parse_double("", 0.45) == 0.45);
    assert(parse_double("nan", 0.45) == 0.45);
    assert(parse_double("NaN", 0.45) == 0.45);
    assert(parse_double("inf", 0.45) == 0.45);
    assert(parse_double("-inf", 0.45) == 0.45);
    assert(parse_double("abc", 0.45) == 0.45);
    assert(std::fabs(parse_double("1.25,0.5", 0.0) - 1.25) < 1e-12);

    // STRATA_EXPERT_CACHE_MIB overflow-safe calculation model
    {
        const int64_t cap_mib = (std::numeric_limits<int64_t>::max)();
        const int vram_reserve_mib = 512;
        const uint64_t total_mib = static_cast<uint64_t>(cap_mib) + static_cast<uint64_t>(vram_reserve_mib);
        const uint64_t max_mib = static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) >> 20;
        const size_t cap_b = total_mib >= max_mib ? (std::numeric_limits<size_t>::max)() : static_cast<size_t>(total_mib << 20);
        assert(cap_b == (std::numeric_limits<size_t>::max)());
    }

    // STRATA_PEER_HOT_AT negative value must clamp to 0, not SIZE_MAX
    {
        const int64_t pa_val = parse_i64("-5", 8700);
        const size_t profile_sz = 10000;
        const size_t at = pa_val > 0 ? (profile_sz < static_cast<size_t>(pa_val) ? profile_sz : static_cast<size_t>(pa_val)) : 0;
        assert(at == 0);
    }

    return 0;
}
'''
        with tempfile.TemporaryDirectory() as td:
            src_path = pathlib.Path(td) / "test_env_cfg.cpp"
            bin_path = pathlib.Path(td) / "test_env_cfg"
            src_path.write_text(cpp_code, encoding="utf-8")
            res = subprocess.run(
                [
                    gxx,
                    "-std=c++20",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{REPO_ROOT / 'engine/include'}",
                    f"-I{REPO_ROOT / 'engine/src'}",
                    str(src_path),
                    "-o",
                    str(bin_path),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, f"Compile failed:\n{res.stderr}")
            run_res = subprocess.run([str(bin_path)], capture_output=True, text=True)
            self.assertEqual(run_res.returncode, 0, f"Runtime failed:\n{run_res.stderr}")


# --- Merged from test_adv_r2_t01_core_deep.py ---

class TestAdvR2T01CoreDeep(unittest.TestCase):
    def test_hard_invariants_zero_static_getenv_and_raw_atoi(self) -> None:
        static_getenv_re = re.compile(r"\bstatic\b[^;{\n]*=[^;\n]*\b(?:std::)?getenv\s*\(")
        atoi_getenv_re = re.compile(r"\b(?:std::)?(?:atoi|atol|atoll|atof)\s*\(\s*(?:std::)?getenv\s*\(")
        violations: list[str] = []
        for path in _iter_owned_cpp_files():
            if any(k in path.name for k in ("_test.", "_bench", "_parity.")):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for idx, line in enumerate(text.splitlines(), start=1):
                stripped = line.lstrip()
                if stripped.startswith("//") or stripped.startswith("*"):
                    continue
                if static_getenv_re.search(line):
                    violations.append(f"static getenv: {path.relative_to(REPO_ROOT)}:{idx}: {line.strip()}")
                if atoi_getenv_re.search(line):
                    violations.append(f"raw ato*(getenv): {path.relative_to(REPO_ROOT)}:{idx}: {line.strip()}")
        self.assertEqual(violations, [], "\n".join(violations))

    def test_conversation_state_async_exception_and_setdevice_check(self) -> None:
        src = (REPO_ROOT / "engine/src/core/conversation_state.cpp").read_text(encoding="utf-8")
        self.assertIn("cudaError_t e = cudaSetDevice(dev);", src)
        self.assertIn("std::atomic<const void*> dst{nullptr}",src)
        self.assertIn("catch (const std::exception&) {\n                a.dst.store(nullptr,std::memory_order_release);",src)
        self.assertIn("a.dst.load(std::memory_order_acquire)!=only",src)
        self.assertIn("if (slot != nullptr) { slot->tag = 0; c.dev_tag = 0; }", src)

    def test_conversation_disk_close_race_and_thread_spawn_rollback(self) -> None:
        src = (REPO_ROOT / "engine/src/core/conversation_disk.cpp").read_text(encoding="utf-8")
        self.assertIn('if (stop_ || !enabled_.load(std::memory_order_acquire)) {', src)
        self.assertIn('error = "conversation disk is closed";', src)
        self.assertIn("image = std::move(queue_.back().image);", src)
        self.assertIn("queue_.pop_back();", src)
        self.assertIn("sync_fallback = true;", src)

    def test_host_copy_pool_partial_spawn_no_terminate_or_deadlock(self) -> None:
        src = (REPO_ROOT / "engine/src/core/conversation_snapshot.cpp").read_text(encoding="utf-8")
        self.assertIn("n_workers_ = static_cast<int>(workers_.size());", src)
        self.assertNotIn("explicit HostCopyPool(int total_threads) : n_workers_(std::max(0, total_threads - 1))", src)

    def test_numa_touch_thread_spawn_no_terminate(self) -> None:
        src = (REPO_ROOT / "engine/src/core/expert_source_helpers.inl").read_text(encoding="utf-8")
        self.assertNotIn("std::thread a(touch, 0), b(touch, 1);", src)
        self.assertIn("if (!spawned_a) touch(0);", src)
        self.assertIn("if (!spawned_b) touch(1);", src)
        self.assertIn("if (a.joinable()) a.join();", src)
        self.assertIn("if (b.joinable()) b.join();", src)

    def test_fetch_worker_pool_quit_and_spawn_failure_guards(self) -> None:
        # The production class is now shared directly with the fault-injection
        # host fixture; inspect the actual header used by expert_source.cpp.
        use = (REPO_ROOT / "engine/src/core/expert_source.cpp").read_text(encoding="utf-8")
        self.assertIn('strata/core/expert_fetch_worker_pool.hpp', use)
        src = (REPO_ROOT / "engine/include/strata/core/expert_fetch_worker_pool.hpp").read_text(encoding="utf-8")
        self.assertGreaterEqual(src.count("if (quit_) return nullptr;"), 2)
        self.assertIn("if (workers_.empty()) {", src)
        self.assertIn("workers_.emplace_back([this] { worker_loop(); });", src)
        self.assertIn("} catch (const std::exception&) {\n                break;\n            }", src)

    def test_ram_stage_spawns_worker_before_mutating_state(self) -> None:
        src = (REPO_ROOT / "engine/src/core/expert_source_resident.inl").read_text(encoding="utf-8")
        start = src.index("bool FileExpertSource::ram_stage(")
        end = src.index("bool FileExpertSource::ram_queued(", start)
        body = src[start:end]
        pos_thread = body.index("ram_thread_ = std::thread")
        pos_insert = body.index("aux->active_keys.insert(key_in);")
        pos_push = body.index("ram_jobs_.push_back(std::move(j));")
        self.assertLess(pos_thread, pos_insert, "ram_thread_ must start before mutating active_keys")
        self.assertLess(pos_thread, pos_push, "ram_thread_ must start before mutating ram_jobs_")

    def test_router_lookahead_double_start_overflow_and_negative_layer_guards(self) -> None:
        src = (REPO_ROOT / "engine/src/core/router_lookahead.inl").read_text(encoding="utf-8")
        self.assertIn('if (thread_.joinable()) { err = "RouterLookahead: already started"; return false; }', src)
        self.assertIn("(uint64_t) SIZE_MAX / (uint64_t) n_expert", src)
        self.assertIn("if (layer < -1 || layer + 1 >= (int64_t) routers_.size() || n_tok <= 0 || x == nullptr) return;", src)

    def test_device_sync_event_pool_release_noexcept_safety(self) -> None:
        src = (REPO_ROOT / "engine/src/core/device.cu").read_text(encoding="utf-8")
        start = src.index("void SyncEventPool::release(")
        end = src.index("void SyncEventPool::drain(", start)
        body = src[start:end]
        self.assertIn("try {", body)
        self.assertIn("bucket.free_events.push_back(handle);", body)
        self.assertIn("catch (...)", body)

    def test_universal_h2d_clears_raw_pointer_before_returning_on_free_error(self) -> None:
        src = (REPO_ROOT / "engine/src/core/universal_h2d.inl").read_text(encoding="utf-8")
        pattern = re.compile(
            r"const auto e = cudaFreeHost\(raw\);\s*raw = aligned = nullptr;\s*reserved = buf_cap = 0;\s*if \(e != cudaSuccess\) return fail",
            re.MULTILINE,
        )
        self.assertIsNotNone(pattern.search(src))

    def test_vmm_unmap_and_free_run_bounds_check_cuda_and_hip(self) -> None:
        src = (REPO_ROOT / "engine/src/core/vmm.cpp").read_text(encoding="utf-8")
        self.assertEqual(
            src.count("if (hi <= lo || base_ == 0 || lo < 0 || hi > chunks()) return;"),
            2,
            "Both CUDA and HIP VmmRange::unmap_and_free_run must validate lo >= 0 && hi <= chunks()",
        )

    def test_cpp20_kv_grow_overflow_and_frontier_runtime(self) -> None:
        cxx = shutil.which("g++") or shutil.which("clang++")
        if cxx is None:
            self.skipTest("no C++20 compiler available")

        harness = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

using cudaStream_t = void*;
using cudaError_t = int;
constexpr cudaError_t cudaSuccess = 0;
inline const char* cudaGetErrorString(cudaError_t) { return "ok"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }

namespace strata::core {
using VmmChunk = uint64_t;
inline uint64_t g_gran = 2ULL << 20;
inline uint64_t vmm_granularity() { return g_gran; }
inline void vmm_chunk_free(VmmChunk) {}
struct VmmRange {
    std::vector<VmmChunk> h;
    uint8_t* base() const { return nullptr; }
    int64_t chunks() const { return static_cast<int64_t>(h.size()); }
    bool mapped(int64_t c) const { return c >= 0 && c < chunks() && h[static_cast<size_t>(c)] != 0; }
    int64_t mapped_count() const {
        int64_t n = 0;
        for (auto v : h) if (v != 0) ++n;
        return n;
    }
    VmmChunk unmap(int64_t c) {
        if (!mapped(c)) return 0;
        VmmChunk old = h[static_cast<size_t>(c)];
        h[static_cast<size_t>(c)] = 0;
        return old;
    }
    bool map_range(int64_t lo, int64_t hi, const std::function<VmmChunk()>& take) {
        for (int64_t c = lo; c < hi; ++c) h[static_cast<size_t>(c)] = take();
        return true;
    }
};

#include "engine/src/core/layer_qsa_kv_grow.inl"
}  // namespace strata::core

int main() {
    using namespace strata::core;
    ElasticPool p;
    p.n_slots = 100;
    p.page_size = 16;
    p.off = {0, 4ULL << 20};
    p.per_slot = {UINT64_MAX / 2, 1ULL << 20};
    p.range.h.assign(8, 0);

    // 1. Overflow-safe pool_chunks: huge slots * per_slot must saturate to INT64_MAX, never wrap small.
    const int64_t c_ovf = pool_chunks(p, 0, 10, 2ULL << 20);
    assert(c_ovf == INT64_MAX);

    // 2. Exact boundary near UINT64_MAX without +G-1 wrap.
    p.per_slot[0] = UINT64_MAX;
    const int64_t c_max = pool_chunks(p, 0, 1, 2ULL << 20);
    assert(c_max == static_cast<int64_t>(UINT64_MAX / (2ULL << 20) + 1ULL));

    // 3. pool_start_frontier must clear prior contents on reuse.
    pool_start_frontier(p);
    assert(p.frontier.size() == 2 && p.frontier[0] == 0 && p.frontier[1] == 2);
    pool_start_frontier(p);
    assert(p.frontier.size() == 2 && p.frontier[0] == 0 && p.frontier[1] == 2);

    // 4. Partial/mismatched frontier size must safely fall back without OOB read.
    p.per_slot[0] = 1ULL << 20;
    p.frontier = {1};  // intentionally shorter than p.off.size() == 2
    assert(pool_slots_mapped(p) == 0);
    assert(pool_mapped_chunks(p, 2ULL << 20) == 0);
    assert(pool_need(p, 32, 2ULL << 20) == 2);

    std::printf("kv_grow_deep_ok\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            src_path = pathlib.Path(td) / "test_kv_grow.cpp"
            bin_path = pathlib.Path(td) / "test_kv_grow"
            src_path.write_text(harness, encoding="utf-8")
            compile_res = subprocess.run(
                [cxx, "-std=c++20", "-Wall", "-Wextra", "-I", str(REPO_ROOT), str(src_path), "-o", str(bin_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                compile_res.returncode,
                0,
                f"compile failed:\nSTDOUT:\n{compile_res.stdout}\nSTDERR:\n{compile_res.stderr}",
            )
            run_res = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
            self.assertEqual(run_res.returncode, 0, f"run failed: {run_res.stderr}")
            self.assertIn("kv_grow_deep_ok", run_res.stdout)


# --- Merged from test_adv_r2_t02_program_deep.py ---

PROGRAM_DIR = REPO_ROOT / "engine" / "src" / "program"


GENERATE_CPP = PROGRAM_DIR / "generate.cpp"


ENV_CONFIG_HPP = PROGRAM_DIR / "generate_env_config.hpp"


ENGINE_DIR = REPO_ROOT / "engine"


def _strip_line_comments(text: str) -> str:
    out = []
    for line in text.splitlines():
        idx = line.find("//")
        out.append(line[:idx] if idx >= 0 else line)
    return "\n".join(out)


class TestProgramDeepAdversarial(unittest.TestCase):
    """Source-level and runtime C++20 adversarial checks for engine/src/program/."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.gen_text = GENERATE_CPP.read_text(encoding="utf-8", errors="replace")
        cls.gen_code = _strip_line_comments(cls.gen_text)
        cls.env_text = ENV_CONFIG_HPP.read_text(encoding="utf-8", errors="replace")

    def test_zero_static_getenv_in_program_dir(self) -> None:
        pat = re.compile(r"\bstatic\b[^;\n]*\bgetenv\s*\(")
        for path in sorted(PROGRAM_DIR.glob("*")):
            if path.suffix not in {".cpp", ".hpp", ".inl"}:
                continue
            code = _strip_line_comments(path.read_text(encoding="utf-8", errors="replace"))
            matches = pat.findall(code)
            self.assertEqual(matches, [], f"static getenv found in {path.name}: {matches}")

    def test_zero_raw_atoi_atol_atoll_atof_in_program_dir(self) -> None:
        pat = re.compile(r"\b(?:std::)?(?:atoi|atol|atoll|atof)\s*\(")
        for path in sorted(PROGRAM_DIR.glob("*")):
            if path.suffix not in {".cpp", ".hpp", ".inl"} or path.name.endswith("_test.cpp"):
                continue
            code = _strip_line_comments(path.read_text(encoding="utf-8", errors="replace"))
            matches = pat.findall(code)
            self.assertEqual(matches, [], f"raw atoi/atol/atoll/atof found in {path.name}: {matches}")

    def test_env_config_helpers_preserve_defaults_on_empty_or_invalid(self) -> None:
        self.assertIn("parse_int(v, 1) != 0", self.env_text)
        self.assertIn("parse_int(v, def) : def", self.env_text)
        self.assertIn("parse_i64(v, def) : def", self.env_text)
        self.assertIn("parse_double(v, def) : def", self.env_text)

    def test_stage_threads_raii_wait_guard(self) -> None:
        self.assertIn("struct WaitGuard", self.gen_text)
        self.assertIn("self->done_.wait(lk", self.gen_text)

    def test_layer_split_ints_parser_rejects_trailing_comma_and_overflow(self) -> None:
        self.assertIn("if (str.empty() || str.back() == ',') return false;", self.gen_text)
        self.assertIn("const auto parsed = cli_num::number<V>(t.c_str());", self.gen_text)

    def test_kfdq_g_stop_has_raii_scope_guard(self) -> None:
        self.assertIn("struct KfdqStopGuard", self.gen_text)
        self.assertIn("kfdq_exit::g_stop.store(nullptr);", self.gen_text)

    def test_serve_request_sampling_bounds_validated(self) -> None:
        for snippet in [
            "if (req_temperature < 0.0f) req_bad_number = true;",
            "if (req_think_temp < 0.0f) req_bad_number = true;",
            "if (req_answer_temp < 0.0f) req_bad_number = true;",
            "if (req_top_k < 0) req_bad_number = true;",
            "if (req_logprobs < 0 || req_logprobs > 20) req_bad_number = true;",
        ]:
            self.assertIn(snippet, self.gen_text, f"Missing serve validation: {snippet}")

    def test_geni_loader_uses_scoped_file_and_catches_bad_alloc(self) -> None:
        self.assertIn('ScopedFile f(std::fopen(emb_path.c_str(), "rb"));', self.gen_text)
        self.assertIn('ve = "out of memory loading image embeddings";', self.gen_text)

    def test_thread_join_raii_guards_present(self) -> None:
        for guard in ("struct ConcReadEnd", "struct AdaptThrJoin", "struct CliAdaptThrJoin"):
            self.assertIn(guard, self.gen_text, f"Missing RAII thread guard: {guard}")

    def test_dump_writers_check_fwrite_return_values(self) -> None:
        for msg in [
            "cannot write final_r at position",
            "cannot write layer dump at position",
            "cannot write half dump at position",
            "short write to %s",
        ]:
            self.assertIn(msg, self.gen_text, f"Missing fwrite error check: {msg}")

    def test_cpp20_runtime_env_config_and_routing_writer(self) -> None:
        cxx = shutil.which("g++") or shutil.which("clang++")
        if cxx is None:
            self.skipTest("No C++ compiler available")

        harness = r"""
#include "generate_env_config.hpp"
#include "swift_routing_writer.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace ec = strata::program::env_cfg;
namespace gn = strata::program::generate_numeric;

static void set_env(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v == nullptr) unsetenv(k);
    else setenv(k, v, 1);
#endif
}

int main() {
    // 1. env_flag_default_on must stay TRUE on unset, empty, or malformed strings; FALSE only on explicit 0
    set_env("STRATA_TEST_R2_FLAG", nullptr);
    assert(ec::env_flag_default_on("STRATA_TEST_R2_FLAG") == true);
    set_env("STRATA_TEST_R2_FLAG", "");
    assert(ec::env_flag_default_on("STRATA_TEST_R2_FLAG") == true);
    set_env("STRATA_TEST_R2_FLAG", "not_a_number");
    assert(ec::env_flag_default_on("STRATA_TEST_R2_FLAG") == true);
    set_env("STRATA_TEST_R2_FLAG", "0");
    assert(ec::env_flag_default_on("STRATA_TEST_R2_FLAG") == false);
    set_env("STRATA_TEST_R2_FLAG", "1");
    assert(ec::env_flag_default_on("STRATA_TEST_R2_FLAG") == true);

    // 2. env_int / env_i64 / env_double must preserve caller defaults on empty/malformed/NaN/Inf
    set_env("STRATA_TEST_R2_INT", "");
    assert(ec::env_int("STRATA_TEST_R2_INT", 42) == 42);
    set_env("STRATA_TEST_R2_INT", "abc");
    assert(ec::env_int("STRATA_TEST_R2_INT", 42) == 42);
    set_env("STRATA_TEST_R2_INT", "0");
    assert(ec::env_int("STRATA_TEST_R2_INT", 42) == 0);
    set_env("STRATA_TEST_R2_INT", "999999999999999999999999");
    assert(ec::env_int("STRATA_TEST_R2_INT", 42) == std::numeric_limits<int>::max());

    set_env("STRATA_TEST_R2_I64", "");
    assert(ec::env_i64("STRATA_TEST_R2_I64", 123456789012LL) == 123456789012LL);
    set_env("STRATA_TEST_R2_I64", "xyz");
    assert(ec::env_i64("STRATA_TEST_R2_I64", 123456789012LL) == 123456789012LL);
    set_env("STRATA_TEST_R2_I64", "77");
    assert(ec::env_i64("STRATA_TEST_R2_I64", 123456789012LL) == 77LL);

    set_env("STRATA_TEST_R2_DBL", "");
    assert(ec::env_double("STRATA_TEST_R2_DBL", 190.0) == 190.0);
    set_env("STRATA_TEST_R2_DBL", "nan");
    assert(ec::env_double("STRATA_TEST_R2_DBL", 190.0) == 190.0);
    set_env("STRATA_TEST_R2_DBL", "inf");
    assert(ec::env_double("STRATA_TEST_R2_DBL", 190.0) == 190.0);
    set_env("STRATA_TEST_R2_DBL", "0.5");
    assert(std::fabs(ec::env_double("STRATA_TEST_R2_DBL", 190.0) - 0.5) < 1e-12);

    // 3. generate_numeric::number overflow and strict grammar checks
    assert(!gn::number<int>("99999999999999999999").has_value());
    assert(!gn::number<int>("12,").has_value());
    assert(!gn::number<int>("").has_value());
    assert(gn::number<int>("+12") == 12);
    assert(!gn::number<int>("+-12").has_value());
    assert(!gn::request_float("nan").has_value());
    assert(!gn::request_float("inf").has_value());
    assert(!gn::request_float("1e-50").has_value());  // underflow to 0 rejected

    // 4. RoutingWriter bounds safety
    std::FILE* tmp = std::tmpfile();
    assert(tmp != nullptr);
    {
        strata::program::RoutingWriter rw;
        rw.file = tmp;
        int32_t ids[2] = {1, 2};
        float w[2] = {0.4f, 0.6f};
        rw.write(0, 1, 2, ids, w, 40);
        assert(!rw.failed && rw.records == 1);
        assert(rw.flush());
        // Out-of-range layer triggers failed flag cleanly
        rw.write(40, 1, 2, ids, w, 40);
        assert(rw.failed);
    }
    std::fclose(tmp);

    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "r2_t02_harness.cpp"
            exe = Path(td) / "r2_t02_harness"
            src.write_text(harness, encoding="utf-8")
            cmd = [
                cxx,
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{PROGRAM_DIR}",
                f"-I{ENGINE_DIR / 'include'}",
                str(src),
                "-o",
                str(exe),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"Compile failed:\n{res.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, f"Runtime harness failed:\n{run.stderr}")


class TestCMakeHygiene(unittest.TestCase):
    """Adversarial structural checks for engine/CMakeLists.txt and engine/cmake/."""

    def test_cmake_if_endif_balanced_and_no_hardcoded_user_paths(self) -> None:
        cmake_files = [ENGINE_DIR / "CMakeLists.txt"] + sorted(
            Path(p) for p in glob.glob(str(ENGINE_DIR / "cmake" / "**" / "*.cmake"), recursive=True)
        )
        self.assertGreater(len(cmake_files), 5)
        user_path_re = re.compile(r"(/home/[a-z]|/Users/|C:\\Users\\)")
        for path in cmake_files:
            depth = 0
            for lineno, raw in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                s = raw.strip()
                if not s or s.startswith("#"):
                    continue
                low = s.lower()
                if re.match(r"^if\s*\(", low):
                    depth += 1
                elif re.match(r"^endif\s*\(", low):
                    depth -= 1
                self.assertGreaterEqual(depth, 0, f"Extra endif at {path}:{lineno}")
                self.assertIsNone(user_path_re.search(s), f"Hardcoded user path at {path}:{lineno}")
            self.assertEqual(depth, 0, f"Unbalanced if/endif in {path}: depth={depth}")


if __name__ == "__main__":
    unittest.main()
