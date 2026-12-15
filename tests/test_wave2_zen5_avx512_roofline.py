"""Wave 2 Lane 9: Ryzen 7 9700X Zen 5 AVX-512 DDR5 Roofline & Zero-Spin Thread Pool invariants."""

from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

OWNED_CPP_FILES = [
    "engine/src/kernels/cpu/iq_avx512.cpp",
    "engine/src/kernels/cpu/kq_avx512.cpp",
    "engine/src/kernels/cpu/expert.cpp",
    "engine/src/kernels/cpu/pool.cpp",
    "engine/src/kernels/cpu/pool_dispatch.inl",
]


def _read(rel_path: str) -> str:
    return (REPO_ROOT / rel_path).read_text(encoding="utf-8")


class TestWave2Zen5Avx512Roofline(unittest.TestCase):
    def test_owned_files_exist(self) -> None:
        for rel in OWNED_CPP_FILES:
            self.assertTrue((REPO_ROOT / rel).is_file(), f"Missing owned file: {rel}")

    def test_strata_zen5_roofline_opt_lockfree_atomic_strtol(self) -> None:
        for rel in [
            "engine/src/kernels/cpu/iq_avx512.cpp",
            "engine/src/kernels/cpu/kq_avx512.cpp",
            "engine/src/kernels/cpu/expert.cpp",
            "engine/src/kernels/cpu/pool.cpp",
        ]:
            src = _read(rel)
            self.assertIn("STRATA_ZEN5_ROOFLINE_OPT", src, f"{rel} missing STRATA_ZEN5_ROOFLINE_OPT")
            self.assertIn("std::atomic<int>", src, f"{rel} must cache toggle in lock-free std::atomic<int>")
            self.assertIn("std::strtol", src, f"{rel} must parse env via std::strtol")
            # Default ON check
            self.assertIn("int resolved = 1;", src, f"{rel} must default STRATA_ZEN5_ROOFLINE_OPT to ON (1)")

    def test_zero_banned_env_patterns(self) -> None:
        banned_patterns = [
            (r"static\s+const\b[^\n;]*\b(?:std::)?getenv\s*\(", "static const ... getenv"),
            (r"\b(?:std::)?atoi\s*\(", "atoi()"),
            (r"atoi\s*\(\s*(?:std::)?getenv\s*\(", "atoi(getenv)"),
        ]
        for rel in OWNED_CPP_FILES:
            src = _read(rel)
            for pattern, label in banned_patterns:
                m = re.search(pattern, src)
                self.assertIsNone(m, f"Banned env pattern ({label}) found in {rel}: {m.group(0) if m else ''}")

    def test_balanced_preprocessor_conditionals(self) -> None:
        if_re = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef)\b")
        endif_re = re.compile(r"^\s*#\s*endif\b")
        for rel in OWNED_CPP_FILES:
            depth = 0
            for lineno, line in enumerate(_read(rel).splitlines(), start=1):
                if if_re.match(line):
                    depth += 1
                elif endif_re.match(line):
                    depth -= 1
                    self.assertGreaterEqual(depth, 0, f"Unmatched #endif at {rel}:{lineno}")
            self.assertEqual(depth, 0, f"Unclosed #if/#ifdef/#ifndef in {rel} (final depth={depth})")

    def test_zen5_l1_l2_software_prefetch_invariants(self) -> None:
        iq = _read("engine/src/kernels/cpu/iq_avx512.cpp")
        self.assertIn("_mm_prefetch", iq)
        self.assertIn("_MM_HINT_T0", iq)
        self.assertIn("_MM_HINT_T1", iq)
        self.assertIn("kZen5IqL2ExtraBytes", iq)
        self.assertIn("iq_prefetch_l2_2lines", iq)
        self.assertIn("iq_prefetch_q8k_block", iq)

        kq = _read("engine/src/kernels/cpu/kq_avx512.cpp")
        self.assertIn("_mm_prefetch", kq)
        self.assertIn("_MM_HINT_T0", kq)
        self.assertIn("_MM_HINT_T1", kq)
        self.assertIn("kq_prefetch_l2", kq)
        self.assertIn("kq_prefetch_q8k_act", kq)

        exp = _read("engine/src/kernels/cpu/expert.cpp")
        self.assertIn("_mm_prefetch", exp)
        self.assertIn("_MM_HINT_T0", exp)
        self.assertIn("_MM_HINT_T1", exp)
        self.assertIn("zen5_prefetch_l2_line", exp)

        pd = _read("engine/src/kernels/cpu/pool_dispatch.inl")
        self.assertIn("zen5_roofline_opt_on()", pd)
        self.assertIn("prefetch_t1", pd)

    def test_cacheline_aligned_dispatch_structures(self) -> None:
        iq = _read("engine/src/kernels/cpu/iq_avx512.cpp")
        self.assertIn("struct alignas(64) IqRuntimeCfg", iq)
        self.assertIn("alignas(64) std::atomic<int> g_iq_zen5_roofline_opt", iq)

        kq = _read("engine/src/kernels/cpu/kq_avx512.cpp")
        self.assertIn("alignas(64) std::atomic<int> g_kq_zen5_roofline_opt", kq)
        self.assertIn("struct alignas(64) Q4KExp", kq)
        self.assertIn("struct alignas(64) Q6KExp", kq)

        exp = _read("engine/src/kernels/cpu/expert.cpp")
        self.assertIn("struct alignas(64) ExpertDispatchCfg", exp)
        self.assertIn("alignas(64) std::atomic<int> g_expert_zen5_roofline_opt", exp)

        pool = _read("engine/src/kernels/cpu/pool.cpp")
        self.assertIn("struct alignas(64) PoolEnvCache", pool)
        self.assertIn("struct alignas(64) Zen5BackoffPolicy", pool)

        pd = _read("engine/src/kernels/cpu/pool_dispatch.inl")
        self.assertIn("struct alignas(64) DrainLocalStats", pd)
        self.assertGreaterEqual(pd.count("alignas(64)"), 10)

    def test_adaptive_short_spin_to_park_backoff_invariants(self) -> None:
        pool = _read("engine/src/kernels/cpu/pool.cpp")
        self.assertIn("pool_adaptive_backoff_pause", pool)
        self.assertIn("std::chrono::microseconds(400)", pool)
        self.assertIn("FUTEX_WAIT_PRIVATE", pool)
        self.assertIn("pool_thread_yield()", pool)

        pd = _read("engine/src/kernels/cpu/pool_dispatch.inl")
        self.assertIn("pool_dispatch_spin_pause", pd)
        self.assertIn("pool_thread_yield()", pd)

    def test_bit_exact_math_and_fallbacks_preserved(self) -> None:
        iq = _read("engine/src/kernels/cpu/iq_avx512.cpp")
        self.assertIn("hsum8_ggml", iq)
        self.assertIn("_mm512_dpwssd_epi32", iq)

        kq = _read("engine/src/kernels/cpu/kq_avx512.cpp")
        self.assertIn("kq256_gu_rows(", kq)
        self.assertIn("kq256_rows(", kq)
        self.assertIn("hsum_float_8", kq)

        exp = _read("engine/src/kernels/cpu/expert.cpp")
        self.assertIn("use_zmm()", exp)
        self.assertIn("expert_oracle_q8_0_enabled()", exp)
        self.assertIn("s2_expert_scalar(", exp)

        pool = _read("engine/src/kernels/cpu/pool.cpp")
        self.assertIn("strata_cpu_pause()", pool)

    def test_cpp20_syntax_check_with_gxx(self) -> None:
        gxx = shutil.which("g++")
        if gxx is None:
            self.skipTest("g++ not available in PATH")
        inc = [
            f"-I{REPO_ROOT / 'engine/include'}",
            f"-I{REPO_ROOT / 'engine/src/kernels/cpu'}",
            f"-I{REPO_ROOT / 'engine/third_party/strata-ggml/ggml/src'}",
            f"-I{REPO_ROOT / 'engine/third_party/strata-ggml/ggml/include'}",
        ]
        avx512_flags = [
            "-mavx512f",
            "-mavx512bw",
            "-mavx512vl",
            "-mavx512dq",
            "-mavx512vnni",
            "-mavx512vbmi",
            "-mavx512vpopcntdq",
            "-mf16c",
            "-mbmi2",
            "-mfma",
        ]
        targets = [
            ("engine/src/kernels/cpu/iq_avx512.cpp", avx512_flags),
            ("engine/src/kernels/cpu/kq_avx512.cpp", avx512_flags),
            ("engine/src/kernels/cpu/expert.cpp", avx512_flags),
            ("engine/src/kernels/cpu/pool.cpp", []),
        ]
        for rel, extra in targets:
            cmd = [gxx, "-std=c++20", "-fsyntax-only", *extra, *inc, str(REPO_ROOT / rel)]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(
                proc.returncode,
                0,
                f"g++ -fsyntax-only failed for {rel}:\n{proc.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
