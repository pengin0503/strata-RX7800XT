#!/usr/bin/env python3
"""Consolidated adversarial regression tests for engine/{kernels,prefill,gpu_mcu,q4lite,quant,image}."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
import pathlib


# --- Merged from test_adv_t02_kernels_prefill.py ---

REPO_ROOT = Path(__file__).resolve().parent.parent


def read_text(rel_path: str) -> str:
    return (REPO_ROOT / rel_path).read_text(encoding="utf-8", errors="replace")


class TestTrack02AdversarialKernelsPrefill(unittest.TestCase):
    def test_01_rdna_gr_compact_q8_null_w_up_guard(self) -> None:
        src = read_text("engine/src/kernels/cuda/rdna_gr.cu")
        # Ensure the non-exact fused fallback is strictly gated by !use_exact && !compact
        # so a failed occupancy query for exact Q8 fused never dereferences null m.a[0].w_up.
        self.assertIn("if (!use_exact && !compact)", src)
        idx_eq8 = src.index("if (use_eq8_fused)")
        idx_guard = src.index("if (!use_exact && !compact)", idx_eq8)
        idx_bf16 = src.index("fused_gr_safe_blocks<T, true, false, false>(dev)", idx_guard)
        self.assertLess(idx_eq8, idx_guard)
        self.assertLess(idx_guard, idx_bf16)

    def test_02_wmma_pfg_guards_and_overflow_bounds(self) -> None:
        shared_pfg = read_text("engine/src/prefill/wmma_gemm_shared_pfg.cuh")
        self.assertRegex(
            shared_pfg,
            r"kernel_shared_pair[\s\S]{0,400}if\s*\(\s*M\s*<=\s*0\s*\)\s*return;",
            "kernel_shared_pair must guard M <= 0 before min(tile.row + r, M - 1)",
        )

        wmma_cu = read_text("engine/src/prefill/wmma_gemm.cu")
        # No 0xFFFFFFFFLL grid64 cap that can sign-overflow signed int b in grouped_tile_origin
        self.assertNotIn("grid64 > 0xFFFFFFFFLL", wmma_cu)
        self.assertGreaterEqual(wmma_cu.count("grid64 > 0x7FFFFFFFLL"), 9)
        # nd + ni overflow guard in hcdown_validate_grid
        self.assertIn("(nd + ni) > (1LL << 30)", wmma_cu)
        # strata_pf_gdn_ab_wmma_launch input validation
        self.assertRegex(
            wmma_cu,
            r"strata_pf_gdn_ab_wmma_launch\([^\)]*\)\s*\{\s*if\s*\(!X\s*\|\|\s*!A\s*\|\|\s*!B\s*\|\|\s*!Y\s*\|\|\s*T\s*<=\s*0",
        )

    def test_03_gr_upmix_v2_guards_and_memory_ordering(self) -> None:
        qsa_cuh = read_text("engine/src/prefill/kernels_moe_qsa.cuh")
        self.assertRegex(
            qsa_cuh,
            r"gr_upmix_v2_kernel[\s\S]{0,450}if\s*\(\s*T\s*<=\s*0\s*\)\s*return;",
        )

        kernels_cu = read_text("engine/src/prefill/kernels.cu")
        self.assertIn("v2_grid_y > 0 && v2_grid_y <= 65535", kernels_cu)
        self.assertIn("g_act_f16_host[dev].store(v, std::memory_order_release)", kernels_cu)
        self.assertIn("g_act_f16_host[dev].load(std::memory_order_acquire)", kernels_cu)

    def test_04_h11p_null_guard_silu_nan_and_launch_check(self) -> None:
        h11p = read_text("engine/src/prefill/moe_fused_iq_hip_h11p.cuh")
        self.assertIn("(PAIR_PREFIX && !tb.cnt)", h11p)
        self.assertIn("(p.even < -88.0f) ? 0.0f", h11p)
        self.assertIn("(gt < -88.0f) ? 0.0f", h11p)

        api = read_text("engine/src/prefill/moe_fused_iq_api.cuh")
        self.assertIn('ck(cudaGetLastError(), "experts_native (h11p gu)")', api)

    def test_05_qsa_prompt_attn_wmma_pair_and_stat_safety(self) -> None:
        pa = read_text("engine/src/kernels/cuda/qsa_prompt_attn_wmma.cuh")
        # The pair specialization must be discarded at compile time for
        # Flash-Next; short prompts still use the ordinary kernel on Swift.
        pair = pa.split("bool launch_wmma(", 1)[1].split("bool launch_wmma_q4(", 1)[0]
        self.assertRegex(pair, r"if constexpr \(Group == 8\) \{[^}]+n_q >= 256;\s*if \(use_pair\)")
        self.assertIn("prompt_attn_wmma_pair_kernel<Group,", pair)
        q4 = pa.split("bool launch_wmma_q4(", 1)[1]
        # The board-qualified Q4 path now accepts Group 1..16: only the
        # smaller groups issue a pair, larger groups issue a single query.
        # Retain a compile-time fallback outside the actual layout contract.
        self.assertRegex(q4, r"if constexpr \(Group < 1 \|\| Group > 16\) \{\s*return false;")
        self.assertIn("constexpr bool kPair = (Group <= 8);", q4)
        self.assertIn("kPair ? ((nb + 1) / 2) : nb", q4)
        q4_kernel = pa.split("prompt_attn_wmma_pair_q4_kernel(", 1)[1]
        self.assertIn("static_assert(Group >= 1 && Group <= 16", q4_kernel)
        self.assertIn("const int qi0 = kPair ? (2 * (int) blockIdx.x) : (int) blockIdx.x;", q4_kernel)
        self.assertRegex(q4_kernel, r"const int qi0 =[^;]+;\s*if \(qi0 >= n_q\) return;")

        # Pair kernel guards qi0 >= n_q
        self.assertRegex(
            pa,
            r"prompt_attn_wmma_pair_kernel[\s\S]{0,600}const int qi0 = 2 \* \(int\) blockIdx\.x;\s*if \(qi0 >= n_q\) return;",
        )
        # STRATA_QSA_STAT checks cudaMemcpy, clamps n to cap, and guards div-by-zero
        self.assertIn("if (groups && mean_n > 0.0 && mean_u > 0.0)", pa)
        self.assertIn("if ((int64_t) n > cap) n = (int) cap;", pa)
        # Zero raw std::atoi / std::atoll in qsa_prompt_attn_wmma.cuh
        self.assertNotIn("std::atoi(", pa)
        self.assertNotIn("std::atoll(", pa)

    def test_06_unchecked_hip_cuda_error_fixes(self) -> None:
        mk = read_text("engine/src/kernels/cuda/megakernel_gdn.cu")
        self.assertRegex(
            mk,
            r"if\s*\(\s*cudaMemset\(p,\s*0,\s*64\)\s*!=\s*cudaSuccess\s*\)\s*\{\s*\(void\)\s*cudaFree\(p\);\s*return nullptr;",
        )

        mh = read_text("engine/src/prefill/moe_helpers.cu")
        self.assertIn('ck(cudaMemcpyAsync(tail_dst, tail, 16, cudaMemcpyDeviceToDevice, s), "gather_native tail")', mh)
        self.assertIn('ck(cudaMemsetAsync((uint8_t*) gu_dst + 2 * gu_half_bytes, 0, zero_bytes, s), "gather_native zero gu")', mh)
        self.assertIn('ck(cudaMemsetAsync((uint8_t*) d_dst + d_bytes, 0, zero_bytes, s), "gather_native zero d")', mh)

        ple = read_text("engine/src/kernels/cuda/ple.cu")
        self.assertIn('ck(cudaMemcpyAsync(d_key, w.pre_key, (size_t) hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st), "ple pre_key")', ple)
        self.assertIn('ck(cudaMemcpyAsync(d_value, w.pre_value, (size_t) n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st), "ple pre_value")', ple)

    def test_07_env_hygiene_hard_invariants(self) -> None:
        cleaned_files = [
            "engine/src/kernels/hip/gfx1101_universal_wmma_prefill.cuh",
            "engine/src/prefill/prefill_env_config.hpp",
            "engine/src/kernels/cuda/dense_i8_tc.cu",
            "engine/src/kernels/cuda/q8_sm60.cuh",
            "engine/src/kernels/cuda/qsa_select_common.cuh",
            "engine/src/kernels/cuda/qsa_select_scores_warp.cuh",
            "engine/src/kernels/ngram_dequant.inl",
            "engine/src/kernels/cuda/qsa_prompt_attn_wmma.cuh",
        ]
        for rel in cleaned_files:
            src = read_text(rel)
            self.assertNotRegex(
                src,
                r"static\s+const\s+\w+\s+\w+\s*=\s*\[\]\s*\{[^}]*getenv",
                f"{rel} must not static-const cache getenv()",
            )
            self.assertNotIn("std::atoi(", src, f"{rel} must not use raw std::atoi()")
            self.assertNotIn("std::atoll(", src, f"{rel} must not use raw std::atoll()")

        # Also verify hipGetLastError() clear on hipGetDeviceProperties failure in universal WMMA header
        uni = read_text("engine/src/kernels/hip/gfx1101_universal_wmma_prefill.cuh")
        self.assertIn("(void) hipGetLastError();", uni)

    def test_08_host_cpp_env_parsers_behavioral(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("g++ not available in environment")

        cpp_src = r'''
#include <cassert>
#include <cstdlib>
#include <iostream>
#include "engine/src/kernels/hip/gfx1101_universal_wmma_prefill.cuh"
#include "engine/src/prefill/prefill_env_config.hpp"

int main() {
    using namespace strata::kernels::gfx1101_wmma;
    using namespace strata::prefill::env_cfg;

    // 1. Dynamic env toggling & malformed inputs for universal_wmma_splitk_max()
    unsetenv("STRATA_GFX1101_UNIVERSAL_WMMA_SPLITK_MAX");
    assert(universal_wmma_splitk_max() == 4);
    setenv("STRATA_GFX1101_UNIVERSAL_WMMA_SPLITK_MAX", "garbage", 1);
    assert(universal_wmma_splitk_max() == 4);
    setenv("STRATA_GFX1101_UNIVERSAL_WMMA_SPLITK_MAX", "0", 1);
    assert(universal_wmma_splitk_max() == 1);
    setenv("STRATA_GFX1101_UNIVERSAL_WMMA_SPLITK_MAX", "999999999999999999999", 1);
    assert(universal_wmma_splitk_max() == 8);
    setenv("STRATA_GFX1101_UNIVERSAL_WMMA_SPLITK_MAX", "2", 1);
    assert(universal_wmma_splitk_max() == 2);

    // 2. Dynamic env toggling & malformed inputs for universal_wmma_splitk_budget_bytes()
    unsetenv("STRATA_PF_VRAM_CAP_MIB");
    assert(universal_wmma_splitk_budget_bytes() == (64ull << 20));
    setenv("STRATA_PF_VRAM_CAP_MIB", "notanumber", 1);
    assert(universal_wmma_splitk_budget_bytes() == (64ull << 20));
    setenv("STRATA_PF_VRAM_CAP_MIB", "-100", 1);
    assert(universal_wmma_splitk_budget_bytes() == (64ull << 20));
    setenv("STRATA_PF_VRAM_CAP_MIB", "2048", 1);
    assert(universal_wmma_splitk_budget_bytes() == (128ull << 20));

    // 3. prefill_env_config dynamic toggling & malformed inputs
    unsetenv("STRATA_TEST_T02_FLAG");
    assert(flag_default_on("STRATA_TEST_T02_FLAG") == true);
    assert(flag_default_off("STRATA_TEST_T02_FLAG") == false);
    setenv("STRATA_TEST_T02_FLAG", "off", 1);
    assert(flag_default_on("STRATA_TEST_T02_FLAG") == false);
    setenv("STRATA_TEST_T02_FLAG", "yes", 1);
    assert(flag_default_off("STRATA_TEST_T02_FLAG") == true);
    setenv("STRATA_TEST_T02_FLAG", "garbage", 1);
    assert(flag_default_off("STRATA_TEST_T02_FLAG") == false);
    setenv("STRATA_TEST_T02_FLAG", "2", 1);
    assert(flag_default_off("STRATA_TEST_T02_FLAG") == true);

    std::cout << "PASS\n";
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "test_env.cpp"
            bin_path = Path(td) / "test_env"
            src_path.write_text(cpp_src, encoding="utf-8")
            cmd = [
                gxx,
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-I",
                str(REPO_ROOT),
                "-I",
                str(REPO_ROOT / "engine" / "include"),
                str(src_path),
                "-o",
                str(bin_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"Compile failed:\n{res.stderr}")
            run_res = subprocess.run([str(bin_path)], capture_output=True, text=True)
            self.assertEqual(run_res.returncode, 0, f"Run failed:\n{run_res.stderr}")
            self.assertIn("PASS", run_res.stdout)

    def test_09_grouped_tile_origin_and_silu_boundary_math(self) -> None:
        # Verify grouped_tile_origin covers all (M, N) tiles bijectively without OOB or duplicates
        def grouped_tile_origin(b: int, M: int, N: int, bm: int, bn: int, gm: int = 8):
            num_m = (M + bm - 1) // bm
            num_n = (N + bn - 1) // bn
            group_tiles = gm * num_n
            group = b // group_tiles
            first_m = group * gm
            gsize = max(1, min(gm, num_m - first_m))
            rem = b - group * group_tiles
            m0 = (first_m + rem % gsize) * bm
            n0 = (rem // gsize) * bn
            return m0, n0

        for M in (1, 64, 65, 127, 128, 129, 1025):
            for N, bn in ((64, 64), (128, 128), (256, 128), (320, 128), (1025, 256)):
                bm = 128
                num_m = (M + bm - 1) // bm
                num_n = (N + bn - 1) // bn
                seen = set()
                for b in range(num_m * num_n):
                    m0, n0 = grouped_tile_origin(b, M, N, bm, bn)
                    self.assertGreaterEqual(m0, 0)
                    self.assertGreaterEqual(n0, 0)
                    self.assertLess(m0, M)
                    self.assertLess(n0, N)
                    seen.add((m0, n0))
                self.assertEqual(len(seen), num_m * num_n)

        # Verify SiLU -inf guard: bitwise identical for finite x >= -88.0, finite 0.0 at -inf
        def silu_guarded(x: float) -> float:
            return 0.0 if x < -88.0 else x / (1.0 + math.exp(-x))

        self.assertEqual(silu_guarded(float("-inf")), 0.0)
        self.assertFalse(math.isnan(silu_guarded(float("-inf"))))
        self.assertEqual(silu_guarded(-100.0), 0.0)
        for x in (-80.0, -10.0, -1.0, 0.0, 1.0, 10.0, 50.0):
            self.assertEqual(silu_guarded(x), x / (1.0 + math.exp(-x)))


# --- Merged from test_adv_t03_q4lite_spec.py ---

OWNED_DIRS = [
    REPO_ROOT / "engine/src/q4lite",
    REPO_ROOT / "engine/src/quant",
    REPO_ROOT / "engine/src/spec",
    REPO_ROOT / "engine/src/ngram",
    REPO_ROOT / "engine/src/image",
]


def _compile_and_run_cpp(src: str, extra_sources: list[pathlib.Path] | None = None,
                         include_dirs: list[pathlib.Path] | None = None) -> subprocess.CompletedProcess:
    gxx = shutil.which("g++")
    if not gxx:
        raise unittest.SkipTest("g++ not available")
    with tempfile.TemporaryDirectory(prefix="strata_t03_") as td:
        td_path = pathlib.Path(td)
        main_cpp = td_path / "harness.cpp"
        bin_path = td_path / "harness"
        main_cpp.write_text(src, encoding="utf-8")
        cmd = [gxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wno-unused-parameter"]
        for inc in (include_dirs or []):
            cmd.extend(["-I", str(inc)])
        cmd.append(str(main_cpp))
        for es in (extra_sources or []):
            cmd.append(str(es))
        cmd.extend(["-o", str(bin_path), "-pthread"])
        comp = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if comp.returncode != 0:
            raise AssertionError(f"g++ compile failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}")
        run = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=30)
        if run.returncode != 0:
            raise AssertionError(f"harness failed (rc={run.returncode}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}")
        return run


class TestTrack03EnvHygiene(unittest.TestCase):
    def test_zero_raw_atoi_on_getenv(self) -> None:
        raw_atoi_re = re.compile(r"\b(?:std::)?atoi\s*\(\s*(?:std::)?getenv\b")
        raw_atoi_var_re = re.compile(r"getenv\s*\([^)]*\)[^\n;]*\n[^\n]*\b(?:std::)?atoi\s*\(")
        offenders: list[str] = []
        for d in OWNED_DIRS:
            for path in sorted(d.rglob("*")):
                if path.suffix not in {".cpp", ".cc", ".c", ".cu", ".hpp", ".h", ".cuh", ".inl", ".inc"}:
                    continue
                txt = path.read_text(encoding="utf-8", errors="ignore")
                code_only = re.sub(r"//[^\n]*", "", txt)
                if raw_atoi_re.search(code_only) or raw_atoi_var_re.search(code_only):
                    offenders.append(str(path.relative_to(REPO_ROOT)))
        self.assertEqual(offenders, [], f"Raw atoi(getenv) found in: {offenders}")

    def test_zero_static_getenv_in_owned_dirs(self) -> None:
        static_getenv_re = re.compile(r"\bstatic\b[^;{}\n]*\b(?:std::)?getenv\s*\(")
        offenders: list[str] = []
        for d in OWNED_DIRS:
            for path in sorted(d.rglob("*")):
                if path.suffix not in {".cpp", ".cc", ".c", ".cu", ".hpp", ".h", ".cuh", ".inl", ".inc"}:
                    continue
                txt = path.read_text(encoding="utf-8", errors="ignore")
                for m in static_getenv_re.finditer(txt):
                    line_no = txt.count("\n", 0, m.start()) + 1
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{line_no}")
        self.assertEqual(offenders, [], f"static ... getenv found in: {offenders}")


class TestTrack03SafetensorsLite(unittest.TestCase):
    def test_safetensors_adversarial_parser_and_io(self) -> None:
        src = r'''
#include "safetensors_lite.hpp"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

using namespace strata::image;

static std::string write_st_file(const std::string& path, const std::string& header, const std::string& body) {
    FILE* f = std::fopen(path.c_str(), "wb");
    assert(f != nullptr);
    uint64_t hlen = header.size();
    assert(std::fwrite(&hlen, 8, 1, f) == 1);
    if (!header.empty()) assert(std::fwrite(header.data(), 1, header.size(), f) == header.size());
    if (!body.empty()) assert(std::fwrite(body.data(), 1, body.size(), f) == body.size());
    std::fclose(f);
    return path;
}

int main() {
    // 1. Truncated \u escape at EOF
    {
        std::string s = "\"abc\\u12\""; st_detail::Parser p(s);
        std::string out;
        assert(!p.str(out));
    }
    // 2. Non-hex \u escape
    {
        std::string s = "\"abc\\u12ZZ\""; st_detail::Parser p(s);
        std::string out;
        assert(!p.str(out));
    }
    // 3. Valid \u escape decoded to the same key as literal ASCII
    {
        std::string s = "\"abc\\u0041z\""; st_detail::Parser p(s);
        std::string out;
        assert(p.str(out));
        assert(out == "abcAz");
    }
    // 4. Deeply nested JSON in skip_value must fail cleanly without stack overflow
    {
        std::string deep(200, '[');
        deep.append(200, ']');
        st_detail::Parser p(deep);
        assert(!p.skip_value());
    }
    // 5. Empty bare value {"__metadata__":} must fail
    {
        std::string s = "{\"__metadata__\":}"; st_detail::Parser p(s);
        assert(!p.skip_value());
    }
    // 6. pread_exact off_t overflow guard
    {
        int fd = ::open("/dev/zero", O_RDONLY);
        assert(fd >= 0);
        unsigned char buf[16];
        const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
        assert(!st_detail::pread_exact(fd, buf, 16, max_off));
        assert(!st_detail::pread_exact(fd, buf, 16, max_off - 4));
        ::close(fd);
    }
    // 7. End-to-end valid safetensors file still parses and reads cleanly
    {
        std::string tmp = "/tmp/strata_t03_valid.safetensors";
        std::string hdr = "{\"__metadata__\":{\"nested\":{\"a\":[1,2,3]}},\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
        float vals[2] = {1.5f, -2.25f};
        std::string body(reinterpret_cast<const char*>(vals), 8);
        write_st_file(tmp, hdr, body);
        StFile sf;
        std::string err = st_read_header(tmp, sf);
        assert(err.empty());
        assert(sf.tensors.size() == 1);
        std::unique_ptr<unsigned char[]> all;
        size_t sz = 0;
        err = st_read_all_parallel(tmp, sf, all, sz, 2);
        assert(err.empty());
        assert(sz == 8);
        float out[2] = {0, 0};
        std::memcpy(out, all.get(), 8);
        assert(out[0] == 1.5f && out[1] == -2.25f);
        std::remove(tmp.c_str());
    }
    return 0;
}
'''
        _compile_and_run_cpp(src, include_dirs=[REPO_ROOT / "engine/src/image/vae"])


class TestTrack03Q4Sampling(unittest.TestCase):
    def test_apply_pen_window_edge_cases_and_parity(self) -> None:
        src = r'''
#include "q4_sampling.hpp"
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

using namespace strata::q4lite;

int main() {
    const int V = 512;
    std::vector<float> base(V);
    for (int i = 0; i < V; ++i) base[i] = (i % 2 == 0 ? 1.0f : -1.0f) * (0.25f * (i % 17 + 1));

    // 1. pen_repeat == 0, < 0, NaN, Inf must never produce Inf/NaN or flip sign
    for (float bad_rep : {0.0f, -1.5f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        std::vector<float> lg = base;
        SpecSampling q;
        q.pen_repeat = bad_rep;
        q.pen_last_n = 16;
        std::vector<int> seq = {1, 2, 3, 2, 1};
        std::vector<int> scratch;
        apply_pen_window(lg.data(), V, q, seq.data(), static_cast<int>(seq.size()), nullptr, 0, scratch);
        assert(lg == base);
    }

    // 2. Non-finite pen_freq / pen_present must not poison logits
    {
        std::vector<float> lg = base;
        SpecSampling q;
        q.pen_freq = std::numeric_limits<float>::quiet_NaN();
        q.pen_present = std::numeric_limits<float>::infinity();
        q.pen_last_n = 16;
        std::vector<int> seq = {1, 2, 3};
        std::vector<int> scratch;
        apply_pen_window(lg.data(), V, q, seq.data(), static_cast<int>(seq.size()), nullptr, 0, scratch);
        assert(lg == base);
    }

    // 3. Negative counts / null pointers must not crash
    {
        std::vector<float> lg = base;
        SpecSampling q;
        q.pen_repeat = 1.2f;
        std::vector<int> scratch;
        apply_pen_window(lg.data(), V, q, nullptr, 5, nullptr, 0, scratch);
        apply_pen_window(lg.data(), V, q, nullptr, -3, nullptr, -1, scratch);
        assert(lg == base);
    }

    // 4. Bit-exact parity between small-window hash path (<=256) and sort path (>256)
    {
        std::vector<int> seq(300);
        for (int i = 0; i < 300; ++i) seq[i] = (i * 37) % V;
        SpecSampling q_small;
        q_small.pen_repeat = 1.15f;
        q_small.pen_freq = 0.05f;
        q_small.pen_present = 0.10f;
        q_small.pen_last_n = 256;

        // Same 256 tokens, but force sort path by setting pen_last_n = 260 and prepending 4 out-of-range tokens (-1)
        std::vector<int> seq_padded = {-1, -1, -1, -1};
        seq_padded.insert(seq_padded.end(), seq.begin() + 44, seq.end());
        SpecSampling q_large = q_small;
        q_large.pen_last_n = 260;

        std::vector<float> lg_a = base, lg_b = base;
        std::vector<int> scratch;
        apply_pen_window(lg_a.data(), V, q_small, seq.data(), static_cast<int>(seq.size()), nullptr, 0, scratch);
        apply_pen_window(lg_b.data(), V, q_large, seq_padded.data(), static_cast<int>(seq_padded.size()), nullptr, 0, scratch);
        assert(std::memcmp(lg_a.data(), lg_b.data(), V * sizeof(float)) == 0);
    }
    return 0;
}
'''
        _compile_and_run_cpp(
            src,
            include_dirs=[REPO_ROOT / "engine/src/q4lite", REPO_ROOT / "engine/include"],
        )


class TestTrack03QuantActRef(unittest.TestCase):
    def test_quant_act_ref_nan_inf_subnormal_and_unaligned(self) -> None:
        src = r'''
#include "internal.hpp"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::quant {
void quantize_q8_0_ref(const float* x, void* y, int64_t n);
void quantize_q8_1_ref(const float* x, void* y, int64_t n);
void quantize_q8_K_ref(const float* x, void* y, int64_t n);
void quantize_q4_0_ref(const float* x, void* y, int64_t n);
}

using namespace strata::quant;

int main() {
    // 1. q8_K_ref with +Inf, -Inf, NaN, and subnormal 1e-40f (where -127/max overflows to -Inf)
    for (float bad : {
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(),
            1e-40f,
            -1e-40f}) {
        std::vector<float> x(QK_K, 0.0f);
        x[0] = bad;
        x[1] = (std::isnan(bad) || std::isinf(bad)) ? 1.5f : 0.0f;  // NaN followed by finite!
        block_q8_K y;
        std::memset(&y, 0x5A, sizeof(y));
        quantize_q8_K_ref(x.data(), &y, QK_K);
        assert(std::isfinite(y.d));
        assert(y.d == 0.0f);
        for (int i = 0; i < QK_K; ++i) assert(y.qs[i] == 0);
        for (int i = 0; i < QK_K / 16; ++i) assert(y.bsums[i] == 0);
    }

    // 2. q8_0_ref, q8_1_ref, q4_0_ref with NaN followed by finite value
    {
        std::vector<float> x(32, 1.0f);
        x[0] = std::numeric_limits<float>::quiet_NaN();
        block_q8_0 y80;
        block_q8_1 y81;
        block_q4_0 y40;
        std::memset(&y80, 0x5A, sizeof(y80));
        std::memset(&y81, 0x5A, sizeof(y81));
        std::memset(&y40, 0x5A, sizeof(y40));
        quantize_q8_0_ref(x.data(), &y80, 32);
        quantize_q8_1_ref(x.data(), &y81, 32);
        quantize_q4_0_ref(x.data(), &y40, 32);
        assert(y80.d == 0 && y81.d == 0 && y81.s == 0 && y40.d == 0);
        for (int i = 0; i < 32; ++i) assert(y80.qs[i] == 0 && y81.qs[i] == 0);
        for (int i = 0; i < 16; ++i) assert(y40.qs[i] == 0);
    }

    // 3. Unaligned k and zero/null guards must be no-op without touching output
    {
        std::vector<float> x(256, 1.0f);
        block_q8_K yk;
        std::memset(&yk, 0x77, sizeof(yk));
        quantize_q8_K_ref(x.data(), &yk, 0);
        quantize_q8_K_ref(nullptr, &yk, 256);
        quantize_q8_K_ref(x.data(), nullptr, 256);
        assert(reinterpret_cast<uint8_t*>(&yk)[0] == 0x77);
    }

    // 4. Normal finite q8_K_ref sanity & exact scale
    {
        std::vector<float> x(QK_K, 0.0f);
        x[7] = 2.0f;
        x[9] = -1.0f;
        block_q8_K y;
        quantize_q8_K_ref(x.data(), &y, QK_K);
        assert(std::isfinite(y.d) && y.d != 0.0f);
        assert(y.qs[7] == -127);
        assert(y.qs[9] == 64 || y.qs[9] == 63);
    }
    return 0;
}
'''
        _compile_and_run_cpp(
            src,
            extra_sources=[REPO_ROOT / "engine/src/quant/act_ref.cpp"],
            include_dirs=[REPO_ROOT / "engine/include", REPO_ROOT / "engine/src/quant"],
        )


class TestTrack03Q4PleHash(unittest.TestCase):
    def test_ple_hash_bounds_and_invalid_inputs(self) -> None:
        src = r'''
#include "strata/q4lite/q4_ple.hpp"
#include <cassert>
#include <cstdint>
#include <vector>

using namespace strata::q4lite;

int main() {
    // 1. Invalid init params must not crash or leave corrupt counts
    {
        PleHash h;
        h.init(1, 8, 1000, 32000, 42, 0, 2);
        assert(h.n_heads == 0 && h.total_rows == 0);
        h.init(9, 8, 1000, 32000, 42, 0, 2);
        assert(h.n_heads == 0 && h.total_rows == 0);
        h.init(3, 0, 1000, 32000, 42, 0, 2);
        assert(h.n_heads == 0 && h.total_rows == 0);
    }
    // 2. Null pointers or uninitialized vectors in rows() must return safely
    {
        PleHash h;
        h.ngram = 3;
        h.heads_per = 8;
        h.n_heads = 16;
        int32_t tok[2] = {10, 20};
        int32_t ctx[2] = {1, 2};
        uint32_t out[32] = {};
        h.rows(tok, 2, ctx, out);          // empty mult/vocab/offset -> safe no-op
        h.rows(nullptr, 2, ctx, out);
        h.rows(tok, 2, nullptr, out);
        h.rows(tok, 2, ctx, nullptr);
    }
    // 3. Valid ngram=3, heads_per=8 fast path bounds check
    {
        PleHash h;
        h.init(3, 8, 1000, 32000, 42, 0, 2);
        assert(h.n_heads == 16 && h.total_rows > 0);
        int32_t tok[4] = {10, 2, 30, -5};
        int32_t ctx[2] = {7, 8};
        uint32_t out[4 * 16] = {};
        h.rows(tok, 4, ctx, out);
        for (int i = 0; i < 4 * 16; ++i) {
            assert(out[i] < h.total_rows);
        }
    }
    return 0;
}
'''
        _compile_and_run_cpp(
            src,
            extra_sources=[REPO_ROOT / "engine/src/q4lite/q4_ple.cpp"],
            include_dirs=[REPO_ROOT / "engine/include"],
        )


class TestTrack03SourceInvariants(unittest.TestCase):
    def test_q4_spec_cu_isfinite_and_refresh_clamp(self) -> None:
        txt = (REPO_ROOT / "engine/src/q4lite/q4_spec.cu").read_text(encoding="utf-8")
        self.assertIn("has_nan |= !isfinite(x);", txt)
        self.assertIn("has_nan |= (!isfinite(v.x)) | (!isfinite(v.y)) | (!isfinite(v.z)) | (!isfinite(v.w));", txt)
        self.assertIn("if (k < 1) k = 1;", txt)
        self.assertIn("if (k > n) k = n;", txt)

    def test_q4_file_validates_before_resize(self) -> None:
        txt = (REPO_ROOT / "engine/src/q4lite/q4_file.cpp").read_text(encoding="utf-8")
        self.assertIn("exceeds buffer limit", txt)
        self.assertIn("element count overflow", txt)
        self.assertIn("manifest has negative MoE counts", txt)
        self.assertIn("gu slab size overflow", txt)

    def test_q4_vision_load_sve_checks_file_size(self) -> None:
        txt = (REPO_ROOT / "engine/src/q4lite/q4_vision.hpp").read_text(encoding="utf-8")
        self.assertIn("h[2] <= INT_MAX / 2 && h[3] <= INT_MAX / 2", txt)
        self.assertIn("n_floats <= (static_cast<uint64_t>(fsz) - sizeof(h)) / sizeof(float)", txt)

    def test_quant_isa_tiers_guard_nonfinite_iscale(self) -> None:
        for rel in [
            "engine/src/quant/x86/q8k_avx1.inc",
            "engine/src/quant/x86/q8k_avx2.inc",
            "engine/src/quant/arm/arm_act.inc",
        ]:
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("!std::isfinite(amax)", txt, rel)
            self.assertIn("!std::isfinite(iscale)", txt, rel)


# --- Merged from test_adv_r2_t03_kernels_deep.py ---

KERNELS_ROOT = REPO_ROOT / "engine" / "src" / "kernels"


INT32_MAX = (1 << 31) - 1  # 2147483647 (0x7fffffff)


def _i32_wrap(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x & 0x80000000 else x


def _simulate_4cell_merge(ids0, ids1, *, guarded: bool):
    """Exact model of qsa_prompt_attn_wmma.cuh 2-pointer 4-cell merge loop."""
    WCH = 32
    n0, n1 = len(ids0), len(ids1)
    p0 = p1 = 0
    out_cells = []
    out_m0 = []
    out_m1 = []
    while p0 < n0 or p1 < n1:
        m0 = 0
        m1 = 0
        k = 0
        c0, c1 = p0, p1
        chunk = []
        while k < WCH and (c0 < n0 or c1 < n1):
            v0 = ids0[c0] if c0 < n0 else INT32_MAX
            v1 = ids1[c1] if c1 < n1 else INT32_MAX
            vmin = v0 if v0 < v1 else v1
            cond = (k <= WCH - 4) and ((vmin & 3) == 0)
            if guarded:
                cond = cond and (vmin <= INT32_MAX - 4)
            if cond:
                eq0 = v0 == vmin
                eq1 = v1 == vmin
                vmin_plus_4 = _i32_wrap(vmin + 4)
                vmin_plus_3 = _i32_wrap(vmin + 3)
                sep0 = eq0 or (v0 >= vmin_plus_4)
                sep1 = eq1 or (v1 >= vmin_plus_4)
                blk0 = (not eq0) or (c0 + 3 < n0 and ids0[c0 + 3] == vmin_plus_3)
                blk1 = (not eq1) or (c1 + 3 < n1 and ids1[c1 + 3] == vmin_plus_3)
                if sep0 and sep1 and blk0 and blk1:
                    chunk.extend([vmin, vmin + 1, vmin + 2, vmin + 3])
                    if eq0:
                        m0 |= 0xF << k
                        c0 += 4
                    if eq1:
                        m1 |= 0xF << k
                        c1 += 4
                    k += 4
                    continue
            chunk.append(vmin)
            if v0 == vmin:
                m0 |= 1 << k
                c0 += 1
            if v1 == vmin:
                m1 |= 1 << k
                c1 += 1
            k += 1
        out_cells.extend(chunk)
        out_m0.append(m0)
        out_m1.append(m1)
        p0, p1 = c0, c1
    return out_cells, out_m0, out_m1


def _prod_kernel_files():
    skip_tokens = (
        "_test.", "_parity.", "_bench.", "_screen.",
        "_hash.", "_determinism.", "_stress.", "_dump.",
    )
    exts = {".cu", ".cuh", ".cpp", ".hpp", ".inl", ".inc", ".h"}
    out = []
    for p in sorted(KERNELS_ROOT.rglob("*")):
        if not p.is_file() or p.suffix not in exts:
            continue
        if any(tok in p.name for tok in skip_tokens):
            continue
        out.append(p)
    return out


class TestAdvR2T03KernelsDeep(unittest.TestCase):
    def test_qsa_prompt_attn_wmma_int32_overflow_guard_and_model(self):
        src = (KERNELS_ROOT / "cuda" / "qsa_prompt_attn_wmma.cuh").read_text(encoding="utf-8")
        self.assertIn(
            "if (k <= WCH - 4 && (vmin & 3) == 0 && vmin <= INT_MAX - 4)",
            src,
            "4-cell fast merge must guard vmin <= INT_MAX - 4 before computing vmin + 4",
        )
        # Boundary case: vmin = INT_MAX - 3 (0x7ffffffc), which is 4-aligned.
        # ids0 has a 4-cell block [INT_MAX-3 .. INT_MAX]; ids1 has [INT_MAX-2].
        # Unchecked int32 wraparound turns vmin+4 into INT_MIN, falsely making
        # sep1 = (INT_MAX-2 >= INT_MIN) == True and corrupting the merge!
        base = INT32_MAX - 3
        ids0 = [base, base + 1, base + 2, base + 3]
        ids1 = [base + 2]
        expected_union = sorted(set(ids0) | set(ids1))

        unguarded_cells, _, _ = _simulate_4cell_merge(ids0, ids1, guarded=False)
        self.assertNotEqual(
            unguarded_cells,
            expected_union,
            "Sanity check: unguarded 32-bit wraparound must reproduce the duplicate/skip bug",
        )

        guarded_cells, _, _ = _simulate_4cell_merge(ids0, ids1, guarded=True)
        self.assertEqual(guarded_cells, expected_union)

        # Normal 4-cell block below INT_MAX - 4 still takes fast path identically.
        ids0_norm = [0, 1, 2, 3, 8, 9, 10, 11, 20]
        ids1_norm = [4, 5, 6, 7, 8, 9, 10, 11, 13]
        guarded_norm, _, _ = _simulate_4cell_merge(ids0_norm, ids1_norm, guarded=True)
        self.assertEqual(guarded_norm, sorted(set(ids0_norm) | set(ids1_norm)))

    def test_fused_gr_persist_checked_allocs_and_null_init(self):
        src = (KERNELS_ROOT / "cuda" / "fused_gr_persist.cuh").read_text(encoding="utf-8")
        self.assertIn("float *dR = nullptr, *dbo = nullptr", src)
        self.assertIn("uint16_t *dwd = nullptr, *dwu = nullptr, *dwi = nullptr;", src)
        self.assertIn("bool alloc_ok =", src)
        self.assertIn("if (!alloc_ok) { (void) cudaGetLastError(); ok = false; }", src)
        # Ensure no raw unchecked cudaMalloc/cudaMemcpy/cudaMemset lines remain
        for i, line in enumerate(src.splitlines(), 1):
            s = line.strip()
            if s.startswith("//"):
                continue
            if re.match(r"^cuda(Malloc|Memcpy|Memset)\s*\(", s) and not any(tok in s for tok in ("==", "!=", "&&", "||")):
                self.fail(f"Unchecked CUDA memory API call at fused_gr_persist.cuh:{i}: {s}")

    def test_native_mmvq_packed_selftest_checked_cuda_calls(self):
        src = (KERNELS_ROOT / "cuda" / "native_mmvq_packed.cuh").read_text(encoding="utf-8")
        self.assertIn("auto cleanup_selftest = [&]()", src)
        self.assertIn("if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess)", src)
        self.assertIn("if (cudaMalloc(&dx, hx.size() * sizeof(Q81Block)) != cudaSuccess", src)
        self.assertRegex(src, r"if \(mmvq_stream_sync\(s\) != cudaSuccess \|\|\s*"
                             r"cudaMemcpy\(a\.data\(\), ya, std::size_t\(nc\) \* n_out \* 4, cudaMemcpyDeviceToHost\) != cudaSuccess \|\|\s*"
                             r"cudaMemcpy\(c\.data\(\), yb, std::size_t\(nc\) \* n_out \* 4, cudaMemcpyDeviceToHost\) != cudaSuccess\)")
        for i, line in enumerate(src.splitlines(), 1):
            s = line.strip()
            if s.startswith("//"):
                continue
            if re.match(r"^cuda(Malloc|Memcpy|StreamCreateWithFlags|EventCreate)\s*\(", s) and not any(tok in s for tok in ("==", "!=", "&&", "||")):
                self.fail(f"Unchecked CUDA API call at native_mmvq_packed.cuh:{i}: {s}")

    def test_cvec_set_enabled_checks_cuda_errors_before_state_flip(self):
        src = (KERNELS_ROOT / "cuda" / "cvec.cu").read_text(encoding="utf-8")
        self.assertIn("bool all_ok = true;", src)
        self.assertIn("if (all_ok) g_on_host = on;", src)
        for i, line in enumerate(src.splitlines(), 1):
            s = line.strip()
            if s.startswith("//"):
                continue
            if re.match(r"^cudaMemcpy\s*\(", s) and not any(tok in s for tok in ("==", "!=", "&&", "||")):
                self.fail(f"Unchecked cudaMemcpy at cvec.cu:{i}: {s}")

    def test_zero_static_var_getenv_and_zero_raw_atoi_getenv_in_prod_kernels(self):
        static_var_getenv = re.compile(
            r"\bstatic\s+(const\s+)?(int|bool|float|double|long|size_t|uint\w+|int\w+|char|auto)\b[^({;]*=.*getenv"
        )
        atoi_re = re.compile(r"\b(std::)?(atoi|atof|atol|atoll)\s*\(")
        violations = []
        for path in _prod_kernel_files():
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            rel = path.relative_to(REPO_ROOT)
            for i, line in enumerate(lines, 1):
                s = line.strip()
                if s.startswith("//"):
                    continue
                if static_var_getenv.search(s):
                    violations.append(f"[static getenv] {rel}:{i}: {s}")
                if atoi_re.search(s):
                    ctx = "\n".join(lines[max(0, i - 5):min(len(lines), i + 2)])
                    if "getenv" in ctx:
                        violations.append(f"[atoi/atoll on getenv] {rel}:{i}: {s}")
        self.assertEqual(violations, [], "Env hygiene violations found:\n" + "\n".join(violations))

    def test_iq_avx1_prefetch_clamp_and_qsa_select_grid_y_guard(self):
        iq1 = (KERNELS_ROOT / "cpu" / "iq_avx1.cpp").read_text(encoding="utf-8")
        self.assertIn("std::strtol(v, &end, 10)", iq1)
        self.assertIn("d > 65536 ? 65536", iq1)

        qsa_sel = (KERNELS_ROOT / "cuda" / "qsa_select.cu").read_text(encoding="utf-8")
        self.assertIn("if (nq <= 0 || nq > 65535) return false;", qsa_sel)


# --- Merged from test_adv_r2_t04_prefill_spec_deep.py ---

def _cpu_flags() -> set[str]:
    try:
        text = pathlib.Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            if line.startswith("flags"):
                return set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return set()


class TestAdvR2T04PrefillSpecDeep(unittest.TestCase):
    def test_gpu_mcu_all_headers_clean_wconversion_and_cooldown_runtime(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("g++ not available")

        headers = sorted((REPO_ROOT / "engine" / "gpu_mcu").glob("*.hpp"))
        self.assertGreaterEqual(len(headers), 9)
        for hdr in headers:
            rel = hdr.relative_to(REPO_ROOT).as_posix()
            proc = subprocess.run(
                [
                    gxx,
                    "-std=c++20",
                    "-Wall",
                    "-Wextra",
                    "-Wconversion",
                    "-Werror",
                    f"-I{REPO_ROOT}",
                    "-x",
                    "c++",
                    "-fsyntax-only",
                    "-",
                ],
                input=f'#include "{rel}"\n',
                text=True,
                capture_output=True,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Header {rel} failed -Wconversion -Werror:\n{proc.stderr}",
            )

        # Runtime check on r24_online_hidden_monitor_steering.hpp cooldown decrement
        cpp = r"""
#include <cassert>
#include <cstdint>
#include "engine/gpu_mcu/r24_online_hidden_monitor_steering.hpp"

int main() {
    using namespace strata::r24::gpu_mcu;
    ProbeDescriptor desc{};
    desc.probe_id = 1;
    desc.enabled = 1;
    desc.threshold = 0.8f;
    desc.release_threshold = 0.4f;
    desc.warning_threshold = 0.6f;
    desc.trigger_dir = ProbeTriggerDirection::kGreaterOrEqual;
    desc.cooldown_steps = 3;

    ProbeRuntimeState st{};
    // Step 1: trigger
    detail::advance_probe_state(st, desc, 0.9, true);
    assert(st.state == ProbeState::kTriggered);

    // Step 2: drop below release -> enters kCooldown with cooldown_remaining == 3
    detail::advance_probe_state(st, desc, 0.1, false);
    assert(st.state == ProbeState::kCooldown);
    assert(st.cooldown_remaining == 3u);

    // Step 3: decrement 3 -> 2
    detail::advance_probe_state(st, desc, 0.1, false);
    assert(st.state == ProbeState::kCooldown);
    assert(st.cooldown_remaining == 2u);

    // Step 4: decrement 2 -> 1
    detail::advance_probe_state(st, desc, 0.1, false);
    assert(st.state == ProbeState::kCooldown);
    assert(st.cooldown_remaining == 1u);

    // Step 5: 1 -> 0 and exit to kIdle
    detail::advance_probe_state(st, desc, 0.1, false);
    assert(st.state == ProbeState::kIdle);
    assert(st.cooldown_remaining == 0u);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "test_mcu.cpp"
            exe = pathlib.Path(td) / "test_mcu"
            src.write_text(cpp, encoding="utf-8")
            c = subprocess.run(
                [gxx, "-std=c++20", "-Wall", "-Wextra", "-Wconversion", "-Werror", f"-I{REPO_ROOT}", str(src), "-o", str(exe)],
                text=True,
                capture_output=True,
            )
            self.assertEqual(c.returncode, 0, c.stderr)
            r = subprocess.run([str(exe)], text=True, capture_output=True)
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_wmma_gdn_ab_launch_alignment_and_gfx11_guard(self) -> None:
        src = (REPO_ROOT / "engine" / "src" / "prefill" / "wmma_gemm.cu").read_text(encoding="utf-8")
        m = re.search(
            r"bool\s+strata_pf_gdn_ab_wmma_launch\([^)]*\)\s*\{(?P<body>[^}]*)\}",
            src,
            re.S,
        )
        self.assertIsNotNone(m, "strata_pf_gdn_ab_wmma_launch definition not found")
        body = m.group("body")
        self.assertIn("reinterpret_cast<uintptr_t>(X)", body)
        self.assertIn("reinterpret_cast<uintptr_t>(A)", body)
        self.assertIn("reinterpret_cast<uintptr_t>(B)", body)
        self.assertIn("& 15u", body)
        self.assertIn("strata_wmma_gfx11_device()", body)

    def test_prefill_gemm_dense_mmq_bounds_and_stride(self) -> None:
        src = (REPO_ROOT / "engine" / "src" / "prefill" / "gemm.cu").read_text(encoding="utf-8")
        self.assertIn("if (T <= 0 || N <= 0 || K <= 0 || K > kMaxK || K % 256 != 0) return false;", src)
        self.assertIn("if (ldy <= 0) ldy = N;\n    if (ldy < N) return false;", src)

    def test_prefill_ring_alloc_zero_raw_atoi(self) -> None:
        src = (REPO_ROOT / "engine" / "src" / "prefill" / "prefill_ring_alloc.inl").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"\b(?:std::)?atoi\s*\(", src), "raw atoi() found in prefill_ring_alloc.inl")
        self.assertIn("std::strtol", src)
        self.assertIn("ERANGE", src)

    def test_prefill_staging_blob_bounds_guard(self) -> None:
        src = (REPO_ROOT / "engine" / "src" / "prefill" / "prefill_staging.inl").read_text(encoding="utf-8")
        self.assertIn("if (jb.bytes > deferred_blob_bytes)", src)

    def test_q4lite_spec_kernel_bounds_and_rollback_guard(self) -> None:
        spec_src = (REPO_ROOT / "engine" / "src" / "q4lite" / "q4_spec.cu").read_text(encoding="utf-8")
        self.assertRegex(
            spec_src,
            r"select_row_t_kernel\([^)]*\)\s*\{\s*if\s*\(n\s*<=\s*0\s*\|\|\s*elems\s*<=\s*0\)\s*return;",
        )
        self.assertRegex(
            spec_src,
            r"tail_prep_t_kernel\([^)]*\)\s*\{\s*if\s*\(N\s*<=\s*0\s*\|\|\s*T\s*<=\s*0\s*\|\|\s*elems\s*<=\s*0\)\s*return;",
        )
        self.assertRegex(
            spec_src,
            r"void\s+tail_prep\([^)]*\)\s*\{\s*if\s*\(N\s*<=\s*0\s*\|\|\s*T\s*<=\s*0\s*\|\|\s*HD\s*<=\s*0\)\s*return;",
        )
        self.assertRegex(
            spec_src,
            r"void\s+ple_hist_commit\([^)]*\)\s*\{\s*const\s+int\s+H\s*=\s*\(K\s*-\s*1\)\s*\*\s*dil;\s*if\s*\(ch\s*<=\s*0\s*\|\|\s*H\s*<=\s*0\)\s*return;",
        )

        mixers_src = (REPO_ROOT / "engine" / "src" / "q4lite" / "q4_mixers_fn.cu").read_text(encoding="utf-8")
        self.assertIn('if (n_keep < 0) { err = "rollback_async: negative n_keep"; return false; }', mixers_src)

    def test_quant_nan_inf_subnormal_parity_runtime(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("g++ not available")

        flags = _cpu_flags()
        inc_a = str(REPO_ROOT / "engine" / "include")
        inc_b = str(REPO_ROOT / "engine" / "src" / "quant")
        act_ref = str(REPO_ROOT / "engine" / "src" / "quant" / "act_ref.cpp")
        act_avx = str(REPO_ROOT / "engine" / "src" / "quant" / "x86" / "act_avx.cpp")
        act_avx2 = str(REPO_ROOT / "engine" / "src" / "quant" / "x86" / "act_avx2.cpp")
        act_avx512 = str(REPO_ROOT / "engine" / "src" / "quant" / "x86" / "act_avx512.cpp")

        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)

            # 1) Compile all x86 tiers to verify clean builds regardless of host CPU flags
            builds = [
                (["-O2"], act_ref, "act_ref_scalar.o"),
                (["-O2", "-mavx512f", "-mf16c"], act_ref, "act_ref_avx512.o"),
                (["-O2", "-mavx", "-mno-avx2", "-mno-fma", "-mno-f16c", "-mno-avx512f"], act_avx, "act_avx.o"),
                (["-O2", "-mavx2", "-mf16c"], act_avx2, "act_avx2.o"),
                (["-O2", "-mavx512f", "-mavx512dq", "-mavx512bw", "-mavx512vl", "-mf16c"], act_avx512, "act_avx512.o"),
            ]
            for cflags, src_file, obj_name in builds:
                res = subprocess.run(
                    [gxx, "-std=c++20", *cflags, f"-I{inc_a}", f"-I{inc_b}", "-c", src_file, "-o", str(td_path / obj_name)],
                    text=True,
                    capture_output=True,
                )
                self.assertEqual(res.returncode, 0, f"Compile failed for {obj_name}:\n{res.stderr}")

            # 2) Execute runtime parity harness on scalar + available SIMD tiers
            harness_cpp = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>
#include "strata/quant/act.hpp"
#include "internal.hpp"
#include "registry.hpp"

using namespace strata::quant;

namespace strata::quant {
ActTable generic_act_table() noexcept;
ActTable avx_act_table() noexcept;
ActTable avx2_act_table() noexcept;
namespace avx512 {
void quantize_q8_0_avx512(const float*, void*, int64_t);
void quantize_q8_1_avx512(const float*, void*, int64_t);
void quantize_q8_K_avx512(const float*, void*, int64_t);
}
}

using QuantizeFn = void (*)(const float*, void*, int64_t);
static QuantizeFn find_fn(ActTable t, Type tp) {
    for (int i = 0; i < t.n; ++i) {
        if (t.v[i].act == tp) return t.v[i].fn;
    }
    return nullptr;
}

static bool all_zero(const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) {
        if (b[i] != 0) return false;
    }
    return true;
}

int main() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    // 3 blocks of 32 (exercises 2-block unroll + odd tail in avx512)
    auto test_q8_0 = [&](QuantizeFn fn, const char* name) {
        assert(fn != nullptr);
        std::vector<float> x(96, 1.0f);
        x[5] = qnan;    // block 0: NaN
        x[32 + 17] = pinf; // block 1: +Inf
        x[64 + 31] = ninf; // block 2 (tail): -Inf
        std::vector<block_q8_0> y(3);
        std::memset(y.data(), 0x5A, y.size() * sizeof(block_q8_0));
        fn(x.data(), y.data(), 96);
        for (int b = 0; b < 3; ++b) {
            if (!all_zero(&y[b], sizeof(block_q8_0))) {
                std::cerr << name << " Q8_0 block " << b << " not zeroed on non-finite\n";
                return 1;
            }
        }
        // Mixed: block 0 finite, block 1 NaN, block 2 finite
        std::fill(x.begin(), x.end(), 1.5f);
        x[32 + 3] = qnan;
        std::memset(y.data(), 0x5A, y.size() * sizeof(block_q8_0));
        fn(x.data(), y.data(), 96);
        assert(!all_zero(&y[0], sizeof(block_q8_0)));
        assert(all_zero(&y[1], sizeof(block_q8_0)));
        assert(!all_zero(&y[2], sizeof(block_q8_0)));
        return 0;
    };

    auto test_q8_1 = [&](QuantizeFn fn, const char* name) {
        assert(fn != nullptr);
        std::vector<float> x(96, 2.0f);
        x[0] = qnan;
        x[32 + 16] = pinf;
        x[64 + 0] = ninf;
        std::vector<block_q8_1> y(3);
        std::memset(y.data(), 0x5A, y.size() * sizeof(block_q8_1));
        fn(x.data(), y.data(), 96);
        for (int b = 0; b < 3; ++b) {
            if (!all_zero(&y[b], sizeof(block_q8_1))) {
                std::cerr << name << " Q8_1 block " << b << " not zeroed on non-finite\n";
                return 1;
            }
        }
        return 0;
    };

    auto test_q8_K = [&](QuantizeFn fn, const char* name) {
        assert(fn != nullptr);
        std::vector<float> x(4 * 256, 0.5f);
        x[13] = qnan;
        x[256 + 129] = pinf;
        x[512 + 255] = ninf;
        // Block 3: subnormal 1e-40f -> iscale = -127 / 1e-40f overflows to -Inf
        std::fill(x.begin() + 768, x.end(), 0.0f);
        x[768 + 7] = 1e-40f;
        std::vector<block_q8_K> y(4);
        std::memset(y.data(), 0x5A, y.size() * sizeof(block_q8_K));
        fn(x.data(), y.data(), 4 * 256);
        for (int b = 0; b < 4; ++b) {
            if (!all_zero(&y[b], sizeof(block_q8_K))) {
                std::cerr << name << " Q8_K block " << b << " not zeroed on non-finite/subnormal\n";
                return 1;
            }
        }
        return 0;
    };

    ActTable gen = generic_act_table();
    if (test_q8_0(find_fn(gen, Type::Q8_0), "generic")) return 1;
    if (test_q8_1(find_fn(gen, Type::Q8_1), "generic")) return 1;
    if (test_q8_K(find_fn(gen, Type::Q8_K), "generic")) return 1;

    // Q4_0 non-finite check
    {
        std::vector<float> x(96, 1.0f);
        x[1] = qnan;
        x[32 + 2] = pinf;
        x[64 + 3] = ninf;
        std::vector<block_q4_0> y(3);
        std::memset(y.data(), 0x5A, y.size() * sizeof(block_q4_0));
        quantize_q4_0_ref(x.data(), y.data(), 96);
        for (int b = 0; b < 3; ++b) {
            if (!all_zero(&y[b], sizeof(block_q4_0))) {
                std::cerr << "generic Q4_0 block " << b << " not zeroed on non-finite\n";
                return 1;
            }
        }
    }

#ifdef TEST_RUN_AVX
    ActTable avx = avx_act_table();
    if (test_q8_0(find_fn(avx, Type::Q8_0), "avx")) return 1;
    if (test_q8_1(find_fn(avx, Type::Q8_1), "avx")) return 1;
    if (test_q8_K(find_fn(avx, Type::Q8_K), "avx")) return 1;
#endif
#ifdef TEST_RUN_AVX2
    ActTable avx2 = avx2_act_table();
    if (test_q8_0(find_fn(avx2, Type::Q8_0), "avx2")) return 1;
    if (test_q8_1(find_fn(avx2, Type::Q8_1), "avx2")) return 1;
    if (test_q8_K(find_fn(avx2, Type::Q8_K), "avx2")) return 1;
#endif
#ifdef TEST_RUN_AVX512
    if (test_q8_0(avx512::quantize_q8_0_avx512, "avx512")) return 1;
    if (test_q8_1(avx512::quantize_q8_1_avx512, "avx512")) return 1;
    if (test_q8_K(avx512::quantize_q8_K_avx512, "avx512")) return 1;

    // Bit-exact finite parity between AVX2 and AVX-512 on 3 blocks of Q8_0 / Q8_1 and 2 blocks of Q8_K
    {
        std::vector<float> xf(512);
        for (size_t i = 0; i < xf.size(); ++i) {
            xf[i] = std::sin(static_cast<float>(i) * 0.37f) * 3.25f;
        }
        std::vector<block_q8_0> a0(16), b0(16);
        find_fn(avx2, Type::Q8_0)(xf.data(), a0.data(), 512);
        avx512::quantize_q8_0_avx512(xf.data(), b0.data(), 512);
        assert(std::memcmp(a0.data(), b0.data(), a0.size() * sizeof(block_q8_0)) == 0);

        std::vector<block_q8_1> a1(16), b1(16);
        find_fn(avx2, Type::Q8_1)(xf.data(), a1.data(), 512);
        avx512::quantize_q8_1_avx512(xf.data(), b1.data(), 512);
        assert(std::memcmp(a1.data(), b1.data(), a1.size() * sizeof(block_q8_1)) == 0);

        std::vector<block_q8_K> a1k(2), ak(2), bk(2), gk(2);
        find_fn(gen, Type::Q8_K)(xf.data(), gk.data(), 512);
        find_fn(avx, Type::Q8_K)(xf.data(), a1k.data(), 512);
        find_fn(avx2, Type::Q8_K)(xf.data(), ak.data(), 512);
        avx512::quantize_q8_K_avx512(xf.data(), bk.data(), 512);
        assert(std::memcmp(gk.data(), a1k.data(), a1k.size() * sizeof(block_q8_K)) == 0);
        assert(std::memcmp(gk.data(), ak.data(), ak.size() * sizeof(block_q8_K)) == 0);
        assert(std::memcmp(gk.data(), bk.data(), bk.size() * sizeof(block_q8_K)) == 0);
    }
#endif
    return 0;
}
"""
            harness_src = td_path / "harness.cpp"
            harness_src.write_text(harness_cpp, encoding="utf-8")

            # Link & run scalar generic + available x86 SIMD tiers
            link_objs = [str(td_path / "act_ref_scalar.o")]
            defines = []
            if "avx" in flags:
                link_objs.append(str(td_path / "act_avx.o"))
                defines.append("-DTEST_RUN_AVX")
            if {"avx2", "f16c"}.issubset(flags):
                link_objs.append(str(td_path / "act_avx2.o"))
                defines.append("-DTEST_RUN_AVX2")
            if {"avx512f", "avx512bw", "avx512vl", "f16c"}.issubset(flags):
                link_objs.append(str(td_path / "act_avx512.o"))
                defines.append("-DTEST_RUN_AVX512")

            exe = td_path / "quant_parity_test"
            link = subprocess.run(
                [gxx, "-std=c++20", "-O2", *defines, f"-I{inc_a}", f"-I{inc_b}", str(harness_src), *link_objs, "-o", str(exe)],
                text=True,
                capture_output=True,
            )
            self.assertEqual(link.returncode, 0, f"Link failed:\n{link.stderr}")
            run = subprocess.run([str(exe)], text=True, capture_output=True)
            self.assertEqual(run.returncode, 0, f"Runtime quant parity failed:\n{run.stderr}")

            # Also run act_ref compiled with -mavx512f -mf16c if CPU supports it
            if {"avx512f", "f16c"}.issubset(flags):
                exe512 = td_path / "quant_ref_avx512_test"
                link512 = subprocess.run(
                    [gxx, "-std=c++20", "-O2", f"-I{inc_a}", f"-I{inc_b}", str(harness_src), str(td_path / "act_ref_avx512.o"), "-o", str(exe512)],
                    text=True,
                    capture_output=True,
                )
                self.assertEqual(link512.returncode, 0, f"Link act_ref avx512 failed:\n{link512.stderr}")
                run512 = subprocess.run([str(exe512)], text=True, capture_output=True)
                self.assertEqual(run512.returncode, 0, f"Runtime act_ref avx512 failed:\n{run512.stderr}")

    def test_safetensors_lite_parallel_read_failure_resets_buf(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("g++ not available")

        cpp = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include "engine/src/image/vae/safetensors_lite.hpp"

int main(int argc, char** argv) {
    assert(argc == 2);
    const std::string path = argv[1];
    strata::image::StFile sf{};
    sf.data_start = 8;
    strata::image::StTensor t{};
    t.begin = 0;
    t.end = 4096; // larger than actual file size
    sf.tensors["w"] = t;

    std::unique_ptr<unsigned char[]> buf;
    size_t sz = 12345;
    std::string err = strata::image::st_read_all_parallel(path, sf, buf, sz, 2);
    assert(!err.empty());
    assert(buf == nullptr);
    assert(sz == 0);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            tiny = td_path / "truncated.safetensors"
            tiny.write_bytes(b"\x00" * 16)
            src = td_path / "test_st.cpp"
            exe = td_path / "test_st"
            src.write_text(cpp, encoding="utf-8")
            c = subprocess.run(
                [gxx, "-std=c++20", "-O2", "-pthread", f"-I{REPO_ROOT}", str(src), "-o", str(exe)],
                text=True,
                capture_output=True,
            )
            self.assertEqual(c.returncode, 0, c.stderr)
            r = subprocess.run([str(exe), str(tiny)], text=True, capture_output=True)
            self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
