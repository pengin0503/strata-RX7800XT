#!/usr/bin/env python3
"""Adversarial regression tests for Round-3 universal dynamic toggles & hardware invariants.

Verifies:
1. All 6 Round-3 dynamic env toggles are dynamically read via std::getenv (never static-const cached)
   and default OFF when unset or empty:
     - STRATA_UNIVERSAL_FUSED_ACT
     - STRATA_UNIVERSAL_KV_MALL_HINT
     - STRATA_HIPBLASLT_ALGO_CACHE
     - STRATA_UNIVERSAL_GRAPH_BUCKETS
     - STRATA_UNIVERSAL_ASYNC_PREFETCH
     - STRATA_ADAPTIVE_SPEC_LEN
2. Hardware & safety invariants remain intact in modified C++/CUDA/HIP sources:
     - <= 52 MiB MALL safe cap (RX 7800 XT 64 MiB Infinity Cache)
     - STRATA_HC_Q8=0 and STRATA_KV_FP8=0 hard guards
     - 0-SSD PASS enforcement (no silent disk spills)
     - CUDA sm_86 parity guards (no unguarded AMD-only builtins in CUDA paths)
3. Compiled C++20 runtime harness verifying live setenv/unsetenv dynamic toggling and boundary behavior
   for kv_mall_hint.hpp, hipblaslt_algo_cache.hpp, and hip_graph_bucket_planner.hpp.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ENGINE_ROOT = REPO_ROOT / "engine"

ROUND3_TOGGLES: dict[str, list[str]] = {
    "STRATA_UNIVERSAL_FUSED_ACT": [
        "engine/src/kernels/cuda/elementwise.cu",
        "engine/src/kernels/cuda/native_gr_postops.cu",
        "engine/src/kernels/cuda/native_ple_postops.cu",
    ],
    "STRATA_UNIVERSAL_KV_MALL_HINT": [
        "engine/include/strata/kernels/kv_mall_hint.hpp",
    ],
    "STRATA_HIPBLASLT_ALGO_CACHE": [
        "engine/include/strata/core/hipblaslt_algo_cache.hpp",
    ],
    "STRATA_UNIVERSAL_GRAPH_BUCKETS": [
        "engine/src/mix/mix_main.cpp",
    ],
    "STRATA_UNIVERSAL_ASYNC_PREFETCH": [
        "engine/src/core/universal_h2d.inl",
        "engine/src/core/pinned.cu",
    ],
    "STRATA_ADAPTIVE_SPEC_LEN": [
        "engine/src/mix/mix_main_serve.inl",
    ],
}

STATIC_CACHE_RE = re.compile(
    r"\bstatic\s+(?:const\s+)?(?:bool|int|auto|size_t|uint\d+_t|int\d+_t|const\s+char\*)\s+\w+\s*="
)


def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return text


class TestRound3UniversalInvariants(unittest.TestCase):
    def test_all_six_round3_toggles_dynamically_read_and_never_static_cached(self):
        for env_name, rel_paths in ROUND3_TOGGLES.items():
            for rel in rel_paths:
                path = REPO_ROOT / rel
                self.assertTrue(path.is_file(), f"Missing expected Round-3 source file: {rel}")
                code = _strip_cpp_comments(path.read_text(encoding="utf-8"))
                lines = code.splitlines()

                # Match direct std::getenv("NAME") or indirect std::getenv(kEnv...) where kEnv... = "NAME".
                direct_hits = [
                    i for i, ln in enumerate(lines)
                    if "getenv(" in ln and f'"{env_name}"' in ln
                ]
                indirect_const = re.search(
                    rf'constexpr\s+const\s+char\*\s+(\w+)\s*=\s*"{re.escape(env_name)}"',
                    code,
                )
                indirect_hits = []
                if indirect_const:
                    sym = indirect_const.group(1)
                    indirect_hits = [
                        i for i, ln in enumerate(lines)
                        if "getenv(" in ln and re.search(rf"\b{re.escape(sym)}\b", ln)
                    ]

                helper_hits = []
                if rel.endswith("/native_gr_postops.cu"):
                    # The native GR path uses the shared live probe instead of
                    # spelling out getenv at each call site.
                    helper_hits = [i for i, line in enumerate(lines)
                                   if f'env_flag_enabled("{env_name}")' in line]
                    self.assertGreater(len(helper_hits), 0)
                    shared = (ENGINE_ROOT / "include/strata/common/rdna3_wave32_primitives.hpp").read_text()
                    self.assertRegex(shared, r"env_flag_tristate\([^)]*\)[^{]*\{[^}]*\}\s*const char\* val = std::getenv\(name\)")
                    self.assertIn("return detail::env_flag_tristate(name) == 1;", shared)
                hits = sorted(set(direct_hits + indirect_hits + helper_hits))
                self.assertGreater(
                    len(hits),
                    0,
                    f"{env_name} must be dynamically read via std::getenv() in {rel}",
                )

                for idx in hits:
                    # Inspect the enclosing block (up to 6 lines before and 4 lines after)
                    # to ensure no static/static-const variable caches the getenv call.
                    window = "\n".join(lines[max(0, idx - 6) : min(len(lines), idx + 5)])
                    self.assertIsNone(
                        STATIC_CACHE_RE.search(window),
                        f"{env_name} in {rel}:{idx + 1} appears to be static-cached:\n{window}",
                    )

    def test_mall_cap_52mib_enforced_across_round3_sources(self):
        kv_mall = (REPO_ROOT / "engine/include/strata/kernels/kv_mall_hint.hpp").read_text(encoding="utf-8")
        self.assertIn("52ULL * 1024ULL * 1024ULL", kv_mall)
        self.assertIn("kUniversalKvMallSafeCapBytes", kv_mall)

        expert_cache = (REPO_ROOT / "engine/src/core/expert_cache.cpp").read_text(encoding="utf-8")
        self.assertIn('#include "universal_h2d.inl"', expert_cache)
        ring = (REPO_ROOT / "engine/src/core/universal_h2d.inl").read_text(encoding="utf-8")
        # One allocation with shared alignment slack, capped *including* padding.
        self.assertIn("kMallCapTotalStagingBytes = 52ULL * 1024ULL * 1024ULL", ring)
        self.assertIn("kMallCapHalfBufferBytes = kMallCapTotalStagingBytes / 2ULL", ring)
        self.assertIn("bytes = (std::min)(2 * target + mask, kMallCapTotalStagingBytes)", ring)
        self.assertIn("cudaHostAlloc(&allocation, bytes, cudaHostAllocDefault)", ring)
        self.assertIn("buf_cap = ((bytes - skip) / 2) & ~mask", ring)

        pinned = (REPO_ROOT / "engine/src/core/pinned.cu").read_text(encoding="utf-8")
        self.assertIn("kPinnedMallCapBytes = 52ULL * 1024ULL * 1024ULL", pinned)
        self.assertIn("kPinnedMallCapBytes / 2ULL", pinned)

    def test_hc_q8_zero_and_kv_fp8_zero_and_zero_ssd_guards_intact(self):
        mix_main = (REPO_ROOT / "engine/src/mix/mix_main.cpp").read_text(encoding="utf-8")
        self.assertIn("hip_graph_bucket_hc_q8_invariant_ok()", mix_main)
        self.assertIn("hip_graph_bucket_kv_fp8_invariant_ok()", mix_main)

        planner = (REPO_ROOT / "engine/include/strata/core/hip_graph_bucket_planner.hpp").read_text(encoding="utf-8")
        self.assertIn("hip_graph_bucket_hc_q8_invariant_ok", planner)
        self.assertIn("hip_graph_bucket_kv_fp8_invariant_ok", planner)
        self.assertIn("hip_graph_bucket_zero_ssd_invariant_ok", planner)
        self.assertIn("STRATA_HC_Q8", planner)
        self.assertIn("STRATA_KV_FP8", planner)
        self.assertIn("STRATA_ZERO_SSD_PASS", planner)

        ple = (REPO_ROOT / "engine/src/ngram/ple_reader.cpp").read_text(encoding="utf-8")
        self.assertRegex(ple, r"inline bool env_flag_eq1\([^)]*\)[^{]*\{\s*const char\* v = std::getenv\(name\);")
        self.assertIn('if (env_flag_eq1("STRATA_STRICT_ZERO_SSD"))', ple)
        self.assertIn('const bool strict_zero_ssd = env_flag_eq1("STRATA_STRICT_ZERO_SSD");', ple)

        for header in ("kv_fp8.hpp", "qsa_decode_attn.hpp"):
            code = (ENGINE_ROOT / "include/strata/kernels" / header).read_text(encoding="utf-8")
            self.assertIn("#if defined(STRATA_KV_FP8) && STRATA_KV_FP8", code)

    def test_sm86_cuda_parity_guards_intact_in_round3_sources(self):
        kv_mall = (REPO_ROOT / "engine/include/strata/kernels/kv_mall_hint.hpp").read_text(encoding="utf-8")
        self.assertIn("#if defined(__HIP_DEVICE_COMPILE__)", kv_mall)
        self.assertIn("global_load_b32 %0, %1, off dlc", kv_mall)
        self.assertIn("s_waitcnt vmcnt(0)", kv_mall)
        self.assertNotIn("__builtin_nontemporal_load", kv_mall)
        self.assertIn("#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350", kv_mall)
        self.assertIn("__ldcs", kv_mall)

        elementwise = (REPO_ROOT / "engine/src/kernels/cuda/elementwise.cu").read_text(encoding="utf-8")
        self.assertIn("#if defined(__HIP_PLATFORM_AMD__)", elementwise)
        self.assertIn("__shfl_down_sync", elementwise)

        ple_postops = (REPO_ROOT / "engine/src/kernels/cuda/native_ple_postops.cu").read_text(encoding="utf-8")
        self.assertIn("#if defined(__HIP_PLATFORM_AMD__)", ple_postops)

        qsa_decode = (REPO_ROOT / "engine/src/kernels/cuda/qsa_decode_attn.cu").read_text(encoding="utf-8")
        self.assertIn("#if defined(__HIP_PLATFORM_AMD__)", qsa_decode)
        self.assertIn("return kv_mall_stream_nt(active_bytes);", qsa_decode)
        self.assertIn("active_bytes > kUniversalKvMallSafeCapBytes && universal_kv_mall_hint_enabled()", kv_mall)

        # Ensure __builtin_amdgcn_ / __builtin_nontemporal_load never appear outside HIP guards
        # in the Round-3 universal headers/kernels.
        for rel in (
            "engine/include/strata/kernels/kv_mall_hint.hpp",
            "engine/src/kernels/cuda/elementwise.cu",
            "engine/src/kernels/cuda/native_gr_postops.cu",
            "engine/src/kernels/cuda/native_ple_postops.cu",
        ):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            if "__builtin_amdgcn_" in txt or "__builtin_nontemporal_load" in txt:
                self.assertTrue(
                    "__HIP_DEVICE_COMPILE__" in txt or "__HIP_PLATFORM_AMD__" in txt or "__HIPCC__" in txt,
                    f"{rel} uses AMD builtin without HIP preprocessor guard",
                )

    def test_compiled_cpp_dynamic_toggles_and_invariants(self):
        cxx = shutil.which("g++") or shutil.which("clang++")
        if cxx is None:
            self.skipTest("No C++ compiler available for runtime invariant harness")

        cpp_src = r"""
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>

#include "strata/kernels/kv_mall_hint.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/core/hipblaslt_algo_cache.hpp"
#include "strata/core/hip_graph_bucket_planner.hpp"

static void set_env_var(const char* k, const char* v) {
    if (v == nullptr) {
        unsetenv(k);
    } else {
        setenv(k, v, 1);
    }
}

int main() {
    using namespace strata::kernels;
    using namespace strata::core;
    static_assert(!kKvFp8Built, "the hardware-free baseline must not enable FP8 KV");

    // 1. STRATA_UNIVERSAL_KV_MALL_HINT: dynamic toggling + 52 MiB MALL cap + overflow safety
    static_assert(kUniversalKvMallSafeCapBytes == 52ULL * 1024ULL * 1024ULL, "MALL cap must be 52 MiB");
    set_env_var("STRATA_UNIVERSAL_KV_MALL_HINT", nullptr);
    assert(!universal_kv_mall_hint_enabled());
    assert(select_kv_mall_policy(16ULL << 20) == KvMallPolicy::Default);
    assert(select_kv_mall_policy(64ULL << 20) == KvMallPolicy::Default);
    assert(!kv_mall_stream_nt(64ULL << 20));

    set_env_var("STRATA_UNIVERSAL_KV_MALL_HINT", "1");
    assert(universal_kv_mall_hint_enabled());
    assert(select_kv_mall_policy(52ULL << 20) == KvMallPolicy::HotResident);
    assert(!kv_mall_stream_nt(52ULL << 20));
    assert(kv_mall_stream_nt((52ULL << 20) + 1ULL));
    assert(select_kv_mall_policy((52ULL << 20) + 1ULL) == KvMallPolicy::ColdStreamNT);

    set_env_var("STRATA_UNIVERSAL_KV_MALL_HINT", "0");
    assert(!universal_kv_mall_hint_enabled());
    assert(select_kv_mall_policy(64ULL << 20) == KvMallPolicy::Default);
    assert(!kv_mall_stream_nt(64ULL << 20));

    set_env_var("STRATA_UNIVERSAL_KV_MALL_HINT", "");
    assert(!universal_kv_mall_hint_enabled());

    assert(estimate_kv_working_set_bytes(0, 1024, 8, 256) == 0ULL);
    assert(estimate_kv_working_set_bytes(-1, 1024, 8, 256) == 0ULL);
    assert(estimate_kv_working_set_bytes(1LL << 40, 1LL << 40, 8, 256) == ~uint64_t{0});

    // 2. STRATA_HIPBLASLT_ALGO_CACHE: dynamic toggling + default OFF + capacity clamping + LRU eviction
    set_env_var("STRATA_HIPBLASLT_ALGO_CACHE", nullptr);
    set_env_var("STRATA_HIPBLASLT_ALGO_CACHE_CAP", nullptr);
    assert(!hipblaslt_algo_cache_enabled());
    assert(hipblaslt_algo_cache_capacity() == kHipblasLtAlgoCacheDefaultCap);

    set_env_var("STRATA_HIPBLASLT_ALGO_CACHE", "1");
    assert(hipblaslt_algo_cache_enabled());
    set_env_var("STRATA_HIPBLASLT_ALGO_CACHE", "0");
    assert(!hipblaslt_algo_cache_enabled());
    set_env_var("STRATA_HIPBLASLT_ALGO_CACHE", "true");
    assert(hipblaslt_algo_cache_enabled());
    set_env_var("STRATA_HIPBLASLT_ALGO_CACHE", "false");
    assert(!hipblaslt_algo_cache_enabled());

    set_env_var("STRATA_HIPBLASLT_ALGO_CACHE_CAP", "1");
    assert(hipblaslt_algo_cache_capacity() == kHipblasLtAlgoCacheMinCap);
    set_env_var("STRATA_HIPBLASLT_ALGO_CACHE_CAP", "999999");
    assert(hipblaslt_algo_cache_capacity() == kHipblasLtAlgoCacheMaxCap);

    HipblasLtAlgoCache<int> cache(2);  // clamped to kHipblasLtAlgoCacheMinCap (16)
    assert(cache.capacity() == kHipblasLtAlgoCacheMinCap);
    int evicted = 0;
    auto on_evict = [&](const HipblasLtShapeKey&, int&) { ++evicted; };
    for (int i = 0; i < static_cast<int>(kHipblasLtAlgoCacheMinCap) + 1; ++i) {
        HipblasLtShapeKey k{i + 1, 128, 128, HipblasLtDtype::BF16, HipblasLtTranspose::OpN, HipblasLtTranspose::OpT};
        cache.put(k, i, on_evict);
    }
    assert(evicted == 1);
    assert(cache.size() == kHipblasLtAlgoCacheMinCap);
    cache.clear(on_evict);
    assert(evicted == static_cast<int>(kHipblasLtAlgoCacheMinCap) + 1);
    assert(cache.size() == 0);

    // 3. STRATA_HC_Q8=0, STRATA_KV_FP8=0, 0-SSD PASS dynamic invariants
    set_env_var("STRATA_HC_Q8", nullptr);
    set_env_var("STRATA_KV_FP8", nullptr);
    set_env_var("STRATA_ZERO_SSD_PASS", nullptr);
    set_env_var("STRATA_ALLOW_SSD_KV_SPILL", nullptr);
    assert(hip_graph_bucket_hc_q8_invariant_ok());
    assert(hip_graph_bucket_kv_fp8_invariant_ok());
    assert(hip_graph_bucket_zero_ssd_invariant_ok());

    set_env_var("STRATA_HC_Q8", "1");
    assert(!hip_graph_bucket_hc_q8_invariant_ok());
    set_env_var("STRATA_HC_Q8", "0");
    assert(hip_graph_bucket_hc_q8_invariant_ok());

    set_env_var("STRATA_KV_FP8", "1");
    assert(!hip_graph_bucket_kv_fp8_invariant_ok());
    set_env_var("STRATA_KV_FP8", "0");
    assert(hip_graph_bucket_kv_fp8_invariant_ok());

    set_env_var("STRATA_ZERO_SSD_PASS", "0");
    assert(!hip_graph_bucket_zero_ssd_invariant_ok());
    set_env_var("STRATA_ZERO_SSD_PASS", "1");
    set_env_var("STRATA_ALLOW_SSD_KV_SPILL", "1");
    assert(!hip_graph_bucket_zero_ssd_invariant_ok());
    set_env_var("STRATA_ALLOW_SSD_KV_SPILL", "0");
    assert(hip_graph_bucket_zero_ssd_invariant_ok());

    std::cout << "ROUND3_UNIVERSAL_INVARIANTS_CPP_PASS\n";
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "round3_invariants_test.cpp"
            bin_path = Path(td) / "round3_invariants_test"
            src_path.write_text(cpp_src, encoding="utf-8")
            compile_cmd = [
                cxx,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{ENGINE_ROOT / 'include'}",
                str(src_path),
                "-o",
                str(bin_path),
            ]
            comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
            self.assertEqual(
                comp.returncode,
                0,
                f"C++ invariant harness failed to compile:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
            )
            run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
            self.assertEqual(
                run.returncode,
                0,
                f"C++ invariant harness failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
            )
            self.assertIn("ROUND3_UNIVERSAL_INVARIANTS_CPP_PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()
