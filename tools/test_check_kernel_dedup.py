#!/usr/bin/env python3
"""Unit tests for tools/check_kernel_dedup.py."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT_PATH = Path(__file__).resolve().parent / "check_kernel_dedup.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("check_kernel_dedup", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_non_trivial_kernel(kernel_name: str, var_prefix: str = "x", *, launch_bounds: bool = True) -> str:
    """Build a realistic >=40-token __global__ kernel body for duplication tests."""
    lb = "__launch_bounds__(256, 2) " if launch_bounds else ""
    v = var_prefix
    return f"""
__global__ {lb}void {kernel_name}(
    const float* __restrict__ {v}_in,
    const float* __restrict__ {v}_w,
    float* __restrict__ {v}_out,
    int {v}_n,
    float {v}_eps
) {{
    const int {v}_tid = threadIdx.x;
    const int {v}_bid = blockIdx.x;
    const int {v}_base = {v}_bid * {v}_n;
    float {v}_acc = 0.0f;
    for (int {v}_i = {v}_tid; {v}_i < {v}_n; {v}_i += blockDim.x) {{
        float {v}_val = {v}_in[{v}_base + {v}_i];
        {v}_acc = fmaf({v}_val, {v}_val, {v}_acc);
    }}
    float {v}_inv = rsqrtf({v}_acc / static_cast<float>({v}_n) + {v}_eps);
    for (int {v}_i = {v}_tid; {v}_i < {v}_n; {v}_i += blockDim.x) {{
        float {v}_val = {v}_in[{v}_base + {v}_i];
        float {v}_wt = {v}_w[{v}_i];
        {v}_out[{v}_base + {v}_i] = {v}_val * {v}_inv * {v}_wt;
    }}
}}
"""


class TestCheckKernelDedup(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_module()

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT_PATH), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_parser_skips_launch_bounds_templates_and_comments(self) -> None:
        src = """
// __global__ void fake_in_comment() {}
#define __global__
#if defined(__HIP_DEVICE_COMPILE__)
template<bool H16, int NT = 256>
__global__ __launch_bounds__(NT, 2)
void real_templated_kernel(const float* a, float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i];
}
#endif
__global__ void forward_decl_only(float* x);
"""
        cleaned = self.mod._strip_comments_and_strings(src)
        g_fns, d_fns = self.mod.extract_functions(
            cleaned, rel_file="engine/src/q4lite/sample.cu", model_dir="engine/src/q4lite"
        )
        self.assertEqual([f.name for f in g_fns], ["real_templated_kernel"])
        self.assertEqual(d_fns, [])

    def test_duplicate_global_kernel_detected_even_with_renamed_vars(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "engine/src/q4lite").mkdir(parents=True)
            (root / "engine/src/ling32").mkdir(parents=True)
            (root / "engine/src/q4lite/a.cu").write_text(
                _make_non_trivial_kernel("q4_rmsnorm_kernel", var_prefix="a"),
                encoding="utf-8",
            )
            (root / "engine/src/ling32/b.cu").write_text(
                _make_non_trivial_kernel("ling32_rmsnorm_kernel", var_prefix="z"),
                encoding="utf-8",
            )
            report = self.mod.run_audit(
                root,
                model_dirs=["engine/src/q4lite", "engine/src/ling32"],
                canonical_dirs=[],
            )
            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(report["counts"]["DUP_GLOBAL_KERNEL"], 1)
            v = report["violations"][0]
            self.assertEqual(v["rule_id"], "DUP_GLOBAL_KERNEL")
            self.assertEqual(v["symbol"], "ling32_rmsnorm_kernel")
            self.assertIn("q4_rmsnorm_kernel", v["matched_ref"])

    def test_thin_wrapper_kernel_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "engine/src/kernels/hip").mkdir(parents=True)
            (root / "engine/src/nemochonk").mkdir(parents=True)
            (root / "engine/src/q4lite").mkdir(parents=True)
            (root / "engine/src/kernels/hip/canon.cuh").write_text(
                _make_non_trivial_kernel("canon_rmsnorm_kernel", var_prefix="c"),
                encoding="utf-8",
            )
            wrapper_src = """
__global__ __launch_bounds__(256, 2)
void model_rmsnorm_wrapper(const float* in, const float* w, float* out, int n, float eps) {
    strata::common::rmsnorm_device_impl(in, w, out, n, eps);
}
"""
            (root / "engine/src/nemochonk/wrap.hip").write_text(wrapper_src, encoding="utf-8")
            (root / "engine/src/q4lite/wrap.cu").write_text(wrapper_src, encoding="utf-8")
            report = self.mod.run_audit(
                root,
                model_dirs=["engine/src/nemochonk", "engine/src/q4lite"],
                canonical_dirs=["engine/src/kernels/hip"],
            )
            self.assertEqual(report["status"], "PASS", msg=report["violations"])
            self.assertEqual(report["counts"]["DUP_GLOBAL_KERNEL"], 0)

    def test_duplicate_wave_primitive_detected_vs_thin_alias_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "engine/src/qwen35").mkdir(parents=True)
            src = """
static __device__ __forceinline__ float warp_max_f(float v) {
    return strata::core::wave32_reduce_max_f32(v);
}

static __device__ __forceinline__ float bad_manual_wave_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor(v, offset, 32);
    }
    return v;
}

static __device__ __forceinline__ int bad_raw_dpp(int v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
}
"""
            (root / "engine/src/qwen35/k.cuh").write_text(src, encoding="utf-8")
            report = self.mod.run_audit(
                root,
                model_dirs=["engine/src/qwen35"],
                canonical_dirs=[],
            )
            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(report["counts"]["DUP_WAVE_PRIMITIVE"], 2)
            flagged = {v["symbol"] for v in report["violations"]}
            self.assertEqual(flagged, {"bad_manual_wave_sum", "bad_raw_dpp"})

    def test_duplicate_gguf_and_safetensors_loader_detected_vs_mapper_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "engine/src/nemochonk").mkdir(parents=True)
            # Good mapper delegating to canonical gguf_reader.hpp
            (root / "engine/src/nemochonk/good_mapper.hpp").write_text(
                '#pragma once\n#include "strata/artifact/gguf_reader.hpp"\n'
                'inline const char* map_tensor_name(int l) { return "blk.0.attn_q.weight"; }\n',
                encoding="utf-8",
            )
            # Bad re-implemented GGUF loader
            (root / "engine/src/nemochonk/bad_gguf.hpp").write_text(
                "#pragma once\n#include <cstdint>\n"
                "constexpr uint32_t kMagic = 0x46554747u;\n"
                "bool open_gguf(uint32_t m) { return m == kMagic; }\n",
                encoding="utf-8",
            )
            # Bad re-implemented io_uring loader
            (root / "engine/src/nemochonk/bad_uring.hpp").write_text(
                "#pragma once\nint init_ring() { return io_uring_setup(64, nullptr); }\n",
                encoding="utf-8",
            )
            report = self.mod.run_audit(
                root,
                model_dirs=["engine/src/nemochonk"],
                canonical_dirs=[],
            )
            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(report["counts"]["DUP_LOADER_IMPL"], 2)
            flagged_files = {v["file"] for v in report["violations"]}
            self.assertEqual(
                flagged_files,
                {"engine/src/nemochonk/bad_gguf.hpp", "engine/src/nemochonk/bad_uring.hpp"},
            )

    def test_allowlist_ratchet_and_strict_stale(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "engine/src/q4lite").mkdir(parents=True)
            allow = root / "tools/kernel_dedup_allowlist.json"
            bad_file = root / "engine/src/q4lite/legacy.cu"
            bad_file.write_text(
                "static __device__ float legacy_sum(float v) {\n"
                "    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor(v, o, 32); }\n"
                "    return v;\n}\n",
                encoding="utf-8",
            )
            # 1. Write allowlist baseline -> passes
            p_write = self._run_cli(
                "--root", str(root),
                "--model-dirs", "engine/src/q4lite",
                "--canonical-dirs", "engine/include/strata/core",
                "--allowlist", str(allow),
                "--write-allowlist",
            )
            self.assertEqual(p_write.returncode, 0, msg=p_write.stderr)
            self.assertTrue(allow.is_file())

            # 2. Check with baseline -> PASS, 1 allowlisted, 0 stale
            p_ok = self._run_cli(
                "--root", str(root),
                "--model-dirs", "engine/src/q4lite",
                "--canonical-dirs", "engine/include/strata/core",
                "--allowlist", str(allow),
                "--strict-stale",
                "--json",
            )
            self.assertEqual(p_ok.returncode, 0, msg=p_ok.stdout + p_ok.stderr)
            data_ok = json.loads(p_ok.stdout)
            self.assertEqual(data_ok["status"], "PASS")
            self.assertEqual(data_ok["allowlisted_count"], 1)
            self.assertEqual(data_ok["stale_allowlist"], [])

            # 3. Adding a NEW unallowlisted primitive -> FAIL
            (root / "engine/src/q4lite/new_dup.cu").write_text(
                "static __device__ float new_sum(float v) {\n"
                "    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor(v, o, 32); }\n"
                "    return v;\n}\n",
                encoding="utf-8",
            )
            p_fail = self._run_cli(
                "--root", str(root),
                "--model-dirs", "engine/src/q4lite",
                "--canonical-dirs", "engine/include/strata/core",
                "--allowlist", str(allow),
                "--json",
            )
            self.assertEqual(p_fail.returncode, 1)
            data_fail = json.loads(p_fail.stdout)
            self.assertEqual(data_fail["counts"]["DUP_WAVE_PRIMITIVE"], 1)

            # 4. Removing both duplications triggers --strict-stale failure
            (root / "engine/src/q4lite/new_dup.cu").unlink()
            bad_file.write_text(
                "static __device__ float legacy_sum(float v) {\n"
                "    return strata::core::wave32_reduce_sum_f32(v);\n}\n",
                encoding="utf-8",
            )
            p_stale = self._run_cli(
                "--root", str(root),
                "--model-dirs", "engine/src/q4lite",
                "--canonical-dirs", "engine/include/strata/core",
                "--allowlist", str(allow),
                "--strict-stale",
                "--json",
            )
            self.assertEqual(p_stale.returncode, 1)
            data_stale = json.loads(p_stale.stdout)
            self.assertEqual(len(data_stale["stale_allowlist"]), 1)

    def test_cli_json_schema_and_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "engine/src/q4lite").mkdir(parents=True)
            (root / "engine/src/q4lite/clean.cu").write_text("int ok() { return 0; }\n", encoding="utf-8")
            p_clean = self._run_cli(
                "--root", str(root),
                "--model-dirs", "engine/src/q4lite",
                "--canonical-dirs", "engine/include/strata/core",
                "--json",
            )
            self.assertEqual(p_clean.returncode, 0, msg=p_clean.stderr)
            payload = json.loads(p_clean.stdout)
            for key in (
                "schema_version", "status", "files_scanned", "counts",
                "allowlisted_count", "stale_allowlist", "violations",
            ):
                self.assertIn(key, payload)
            self.assertEqual(payload["status"], "PASS")

            # Non-existent --root returns exit code 2
            p_err = self._run_cli("--root", str(root / "does_not_exist"), "--json")
            self.assertEqual(p_err.returncode, 2)

    def test_default_model_dirs_scan_inkling2_and_split(self) -> None:
        self.assertEqual(
            set(self.mod.DEFAULT_MODEL_DIRS),
            {
                "engine/src/nemochonk",
                "engine/src/q4lite",
                "engine/src/qwen35",
                "engine/src/ling32",
                "engine/src/inkling2",
                "engine/src/split",
            },
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "engine/src/inkling2").mkdir(parents=True)
            (root / "engine/src/split").mkdir(parents=True)
            (root / "engine/src/inkling2/ink_k.cu").write_text(
                _make_non_trivial_kernel("ink_rmsnorm_kernel", var_prefix="i"),
                encoding="utf-8",
            )
            (root / "engine/src/split/split_k.cu").write_text(
                _make_non_trivial_kernel("split_rmsnorm_kernel", var_prefix="s"),
                encoding="utf-8",
            )
            # Call run_audit with default model_dirs (no override)
            report = self.mod.run_audit(root, canonical_dirs=[])
            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(report["model_files_scanned"], 2)
            self.assertEqual(report["counts"]["DUP_GLOBAL_KERNEL"], 1)
            v = report["violations"][0]
            self.assertEqual(v["file"], "engine/src/split/split_k.cu")
            self.assertEqual(v["symbol"], "split_rmsnorm_kernel")
            self.assertIn("engine/src/inkling2/ink_k.cu:ink_rmsnorm_kernel", v["matched_ref"])

    def test_loader_check_ignores_unit_test_fixtures_but_catches_production(self) -> None:
        gguf_fixture = (
            "#include <cstdint>\n"
            "constexpr uint32_t kGgufMagic = 0x46554747u;\n"
            "void write_synthetic_gguf() { (void)kGgufMagic; }\n"
        )
        safetensors_fixture = (
            'const char* hdr = "{\"__metadata__\": {}, \"w\": {\"data_offsets\": [0, 8]}}";\n'
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "engine/src/qwen35").mkdir(parents=True)
            (root / "engine/src/inkling2").mkdir(parents=True)
            # Unit test fixture files must NOT be flagged for DUP_LOADER_IMPL
            (root / "engine/src/qwen35/q36_metadata_test.cpp").write_text(gguf_fixture, encoding="utf-8")
            (root / "engine/src/qwen35/loader_test.cu").write_text(safetensors_fixture, encoding="utf-8")
            (root / "engine/src/qwen35/fixture_test.hpp").write_text(gguf_fixture, encoding="utf-8")
            (root / "engine/src/inkling2/test_gguf_header.cpp").write_text(gguf_fixture, encoding="utf-8")
            # Production files MUST still be flagged
            (root / "engine/src/inkling2/prod_gguf_reader.cpp").write_text(gguf_fixture, encoding="utf-8")
            (root / "engine/src/inkling2/prod_st_reader.hpp").write_text(safetensors_fixture, encoding="utf-8")

            report = self.mod.run_audit(
                root,
                model_dirs=["engine/src/qwen35", "engine/src/inkling2"],
                canonical_dirs=[],
            )
            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(report["counts"]["DUP_LOADER_IMPL"], 2)
            flagged_files = {v["file"] for v in report["violations"]}
            self.assertEqual(
                flagged_files,
                {
                    "engine/src/inkling2/prod_gguf_reader.cpp",
                    "engine/src/inkling2/prod_st_reader.hpp",
                },
            )


    def test_raw_atoi_getenv_detected_in_model_dirs_and_ignored_in_tests(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "engine/src/q4lite").mkdir(parents=True)
            (root / "engine/src/inkling2").mkdir(parents=True)
            # Good canonical helper usage + commented raw atoi(getenv) must pass
            (root / "engine/src/q4lite/good_env.cpp").write_text(
                '#include "strata/platform/host_helpers.hpp"\n'
                '// int old = std::atoi(std::getenv("STRATA_OLD"));\n'
                'int v = strata::platform::parse_env_int("STRATA_X", 1);\n',
                encoding="utf-8",
            )
            # Unit test file with raw atoi(getenv) must be ignored
            (root / "engine/src/q4lite/env_helper_test.cpp").write_text(
                '#include <cstdlib>\nint t() { return std::atoi(std::getenv("STRATA_TEST")); }\n',
                encoding="utf-8",
            )
            # Production files with raw std::atoi(std::getenv(...)) / atoll(getenv(...)) must fail
            (root / "engine/src/q4lite/bad_env.cpp").write_text(
                '#include <cstdlib>\nint bad() { return std::atoi(std::getenv("STRATA_BAD")); }\n',
                encoding="utf-8",
            )
            (root / "engine/src/inkling2/bad_env2.hpp").write_text(
                '#include <cstdlib>\ninline long long bad2() { return atoll(getenv("STRATA_BAD2")); }\n',
                encoding="utf-8",
            )
            report = self.mod.run_audit(
                root,
                model_dirs=["engine/src/q4lite", "engine/src/inkling2"],
                canonical_dirs=[],
            )
            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(report["counts"]["DUP_RAW_ATOI_GETENV"], 2)
            flagged_files = {v["file"] for v in report["violations"]}
            self.assertEqual(
                flagged_files,
                {"engine/src/q4lite/bad_env.cpp", "engine/src/inkling2/bad_env2.hpp"},
            )

    def test_check_env_hygiene_scans_core_and_static_getenv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "engine/src/split").mkdir(parents=True)
            (root / "engine/src/core").mkdir(parents=True)
            (root / "engine/src/split/cached_env.cpp").write_text(
                '#include <cstdlib>\n'
                'const char* f() { static const char* cached = std::getenv("STRATA_CACHE"); return cached; }\n',
                encoding="utf-8",
            )
            (root / "engine/src/core/core_bad.cpp").write_text(
                '#include <cstdlib>\n'
                'int c_bad() { return std::atoi(std::getenv("STRATA_CORE_BAD")); }\n'
                'const char* c_stat() { static const char* s = std::getenv("STRATA_CORE_STAT"); return s; }\n',
                encoding="utf-8",
            )
            # Without --check-env-hygiene, engine/src/core/ and static getenv are NOT flagged
            p_default = self._run_cli(
                "--root", str(root),
                "--model-dirs", "engine/src/split",
                "--canonical-dirs", "engine/include/strata/core",
                "--json",
            )
            self.assertEqual(p_default.returncode, 0, msg=p_default.stdout + p_default.stderr)
            d_default = json.loads(p_default.stdout)
            self.assertEqual(d_default["status"], "PASS")
            self.assertFalse(d_default["env_hygiene_enabled"])
            self.assertEqual(d_default["core_hygiene_files_scanned"], 0)

            # With --check-env-hygiene, both engine/src/core/ and static getenv are caught
            p_hygiene = self._run_cli(
                "--root", str(root),
                "--model-dirs", "engine/src/split",
                "--canonical-dirs", "engine/include/strata/core",
                "--check-env-hygiene",
                "--json",
            )
            self.assertEqual(p_hygiene.returncode, 1, msg=p_hygiene.stdout + p_hygiene.stderr)
            d_hygiene = json.loads(p_hygiene.stdout)
            self.assertEqual(d_hygiene["status"], "FAIL")
            self.assertTrue(d_hygiene["env_hygiene_enabled"])
            self.assertEqual(d_hygiene["core_hygiene_files_scanned"], 1)
            self.assertEqual(d_hygiene["counts"]["DUP_RAW_ATOI_GETENV"], 1)
            self.assertEqual(d_hygiene["counts"]["DUP_STATIC_GETENV"], 2)

if __name__ == "__main__":
    unittest.main()
