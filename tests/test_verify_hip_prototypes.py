#!/usr/bin/env python3
"""Unit tests for `tools/verify_hip_prototypes.py`."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

# Ensure `tools/` is importable regardless of working directory
REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import verify_hip_prototypes as vhp  # noqa: E402


CLEAN_CUH = """#pragma once

#ifndef STRATA_RX7800XT_SAMPLE_PROTO
#define STRATA_RX7800XT_SAMPLE_PROTO 0
#endif

#include <cstdint>

namespace strata::rx7800xt::sample {

struct alignas(16) TileConfig {
    uint32_t tile_m = 64;
    uint32_t tile_n = 64;
    uint32_t lds_bytes = 32256;
    uint32_t group_size = 8;
};

constexpr bool kDefaultEnabled = (STRATA_RX7800XT_SAMPLE_PROTO != 0);

#if STRATA_RX7800XT_SAMPLE_PROTO
__device__ inline void kernel_body() {
    __shared__ __align__(16) float smem[256];
    float4 v{};
    smem[0] = v.x;
}
#endif

}  // namespace strata::rx7800xt::sample
"""


class VerifyHipPrototypesTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_cuh(self, name: str, content: str) -> Path:
        path = self.root / name
        path.write_text(content, encoding="utf-8")
        return path

    def _run_cli(self, *args: str) -> tuple[int, str, str]:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with mock.patch("sys.stdout", out_buf), mock.patch("sys.stderr", err_buf):
            code = vhp.main(list(args))
        return code, out_buf.getvalue(), err_buf.getvalue()

    def test_clean_cuh_passes_without_syntax_check(self) -> None:
        self._write_cuh("clean_proto_gfx1101.cuh", CLEAN_CUH)
        code, stdout, stderr = self._run_cli("--dir", str(self.root), "--json")
        self.assertEqual(code, 0, f"Expected PASS, got stderr={stderr} stdout={stdout}")
        data = json.loads(stdout)
        self.assertEqual(data["status"], "PASS")
        self.assertEqual(data["files_checked"], 1)
        self.assertEqual(data["passed_files"], 1)
        self.assertEqual(data["failed_files"], 0)
        self.assertEqual(data["p0_findings"], 0)
        self.assertTrue(data["results"][0]["has_pragma_once"])
        self.assertEqual(data["results"][0]["opt_in_guards"], ["STRATA_RX7800XT_SAMPLE_PROTO"])

    def test_missing_pragma_once_fails(self) -> None:
        no_pragma = CLEAN_CUH.replace("#pragma once", "// no pragma once")
        self._write_cuh("no_pragma_gfx1101.cuh", no_pragma)
        code, stdout, _ = self._run_cli("--dir", str(self.root), "--json")
        self.assertEqual(code, 1)
        data = json.loads(stdout)
        self.assertEqual(data["status"], "FAIL")
        codes = {v["code"] for v in data["results"][0]["violations"]}
        self.assertIn("MISSING_PRAGMA_ONCE", codes)

    def test_missing_opt_in_guard_fails(self) -> None:
        no_guard = """#pragma once
#include <cstdint>
namespace strata { constexpr uint32_t kWaveSize = 32; }
"""
        self._write_cuh("missing_guard_gfx1101.cuh", no_guard)
        code, stdout, _ = self._run_cli("--dir", str(self.root), "--json")
        self.assertEqual(code, 1)
        data = json.loads(stdout)
        self.assertEqual(data["status"], "FAIL")
        codes = {v["code"] for v in data["results"][0]["violations"]}
        self.assertIn("MISSING_OPT_IN_GUARD", codes)

    def test_default_on_opt_in_guard_fails(self) -> None:
        default_on = """#pragma once
#ifndef STRATA_RX7800XT_BAD_DEFAULT
#define STRATA_RX7800XT_BAD_DEFAULT 1
#endif
"""
        self._write_cuh("default_on_gfx1101.cuh", default_on)
        code, stdout, _ = self._run_cli("--dir", str(self.root), "--json")
        self.assertEqual(code, 1)
        data = json.loads(stdout)
        codes = {v["code"] for v in data["results"][0]["violations"]}
        self.assertIn("MISSING_OPT_IN_GUARD", codes)
        self.assertIn("OPT_IN_GUARD_DEFAULT_ON", codes)

    def test_p0_hazard_strata_kv_fp8_fails(self) -> None:
        fp8_hazard = """#pragma once
#ifndef STRATA_RX7800XT_FP8_HAZARD
#define STRATA_RX7800XT_FP8_HAZARD 0
#endif
#define STRATA_KV_FP8 1
"""
        self._write_cuh("fp8_hazard_gfx1101.cuh", fp8_hazard)
        code, stdout, _ = self._run_cli("--dir", str(self.root), "--json")
        self.assertEqual(code, 1)
        data = json.loads(stdout)
        self.assertEqual(data["status"], "FAIL")
        self.assertGreaterEqual(data["p0_findings"], 1)
        codes = {v["code"] for v in data["results"][0]["violations"]}
        self.assertIn("GFX1101_STRATA_KV_FP8", codes)

    def test_p0_hazard_unaligned_shared_with_vec16_fails(self) -> None:
        unaligned_shared = """#pragma once
#ifndef STRATA_RX7800XT_UNALIGNED_SMEM
#define STRATA_RX7800XT_UNALIGNED_SMEM 0
#endif
#if STRATA_RX7800XT_UNALIGNED_SMEM
__device__ inline void bad_kernel() {
    __shared__ float smem[256];
    float4 v{};
    smem[0] = v.x;
}
#endif
"""
        self._write_cuh("unaligned_smem_gfx1101.cuh", unaligned_shared)
        code, stdout, _ = self._run_cli("--dir", str(self.root), "--json")
        self.assertEqual(code, 1)
        data = json.loads(stdout)
        self.assertEqual(data["status"], "FAIL")
        self.assertGreaterEqual(data["p0_findings"], 1)
        codes = {v["code"] for v in data["results"][0]["violations"]}
        self.assertIn("GFX1101_SHARED_UNALIGNED_16B", codes)

    def test_p0_hazard_nontemporal_and_sdot8_fail(self) -> None:
        isa_hazard = """#pragma once
#ifndef STRATA_RX7800XT_ISA_HAZARD
#define STRATA_RX7800XT_ISA_HAZARD 0
#endif
#if STRATA_RX7800XT_ISA_HAZARD
__device__ inline int bad_isa(const int* p, int a, int b, int c) {
    int x = __builtin_nontemporal_load(p);
    return __builtin_amdgcn_sdot8(a, b, c + x, false);
}
#endif
"""
        self._write_cuh("isa_hazard_gfx1101.cuh", isa_hazard)
        code, stdout, _ = self._run_cli("--dir", str(self.root), "--json")
        self.assertEqual(code, 1)
        data = json.loads(stdout)
        self.assertGreaterEqual(data["p0_findings"], 2)
        codes = {v["code"] for v in data["results"][0]["violations"]}
        self.assertIn("GFX1101_NONTEMPORAL_SLC_MISUSE", codes)
        self.assertIn("GFX1101_FORBIDDEN_CDNA_SDOT8", codes)

    @unittest.skipUnless(shutil.which("g++") is not None, "g++ is required for --check-syntax tests")
    def test_check_syntax_clean_cuh_passes_with_gpp(self) -> None:
        self._write_cuh("syntax_ok_gfx1101.cuh", CLEAN_CUH)
        code, stdout, stderr = self._run_cli("--dir", str(self.root), "--check-syntax", "--json")
        self.assertEqual(code, 0, f"Expected g++ PASS, got stderr={stderr} stdout={stdout}")
        data = json.loads(stdout)
        self.assertEqual(data["status"], "PASS")
        self.assertTrue(data["check_syntax"])
        syn = data["results"][0]["syntax_check"]
        self.assertIsNotNone(syn)
        self.assertTrue(syn["ran"])
        self.assertTrue(syn["passed"])
        self.assertEqual(syn["returncode"], 0)

    @unittest.skipUnless(shutil.which("g++") is not None, "g++ is required for --check-syntax tests")
    def test_check_syntax_broken_cuh_fails_with_gpp(self) -> None:
        broken_cuh = """#pragma once
#ifndef STRATA_RX7800XT_BROKEN_SYNTAX
#define STRATA_RX7800XT_BROKEN_SYNTAX 0
#endif

namespace strata {
    int broken_fn(int x { return x + ; }
}
"""
        self._write_cuh("syntax_bad_gfx1101.cuh", broken_cuh)
        code, stdout, _ = self._run_cli("--dir", str(self.root), "--check-syntax", "--json")
        self.assertEqual(code, 1)
        data = json.loads(stdout)
        self.assertEqual(data["status"], "FAIL")
        syn = data["results"][0]["syntax_check"]
        self.assertTrue(syn["ran"])
        self.assertFalse(syn["passed"])
        self.assertNotEqual(syn["returncode"], 0)
        codes = {v["code"] for v in data["results"][0]["violations"]}
        self.assertIn("SYNTAX_CHECK_FAILED", codes)

    def test_empty_and_missing_directories_fail(self) -> None:
        # Empty directory
        code_empty, stdout_empty, _ = self._run_cli("--dir", str(self.root), "--json")
        self.assertEqual(code_empty, 1)
        data_empty = json.loads(stdout_empty)
        self.assertEqual(data_empty["status"], "FAIL")
        self.assertEqual(data_empty["directory_violations"][0]["code"], "NO_CUH_FILES")

        # Missing directory
        missing_dir = self.root / "does_not_exist"
        code_missing, stdout_missing, _ = self._run_cli("--dir", str(missing_dir), "--json")
        self.assertEqual(code_missing, 1)
        data_missing = json.loads(stdout_missing)
        self.assertEqual(data_missing["status"], "FAIL")
        self.assertEqual(data_missing["directory_violations"][0]["code"], "DIRECTORY_NOT_FOUND")

    def test_all_9_round31_prototypes_batch_with_require_all_9(self) -> None:
        for filename, spec in vhp.ROUND31_PROTOTYPES.items():
            macro = spec.guard_macro if hasattr(spec, "guard_macro") else str(spec)
            stub = (
                "#pragma once\n"
                f"#ifndef {macro}\n"
                f"#define {macro} 0\n"
                "#endif\n"
                "#include <cstdint>\n"
                f"namespace strata::r31 {{ constexpr uint32_t kGuard_{macro} = {macro}; }}\n"
            )
            self._write_cuh(filename, stub)

        args = ["--dir", str(self.root), "--require-all-9", "--json"]
        if shutil.which("g++") is not None:
            args.append("--check-syntax")
        code, stdout, stderr = self._run_cli(*args)
        self.assertEqual(code, 0, f"Expected all-9 PASS, stderr={stderr} stdout={stdout}")
        data = json.loads(stdout)
        self.assertEqual(data["status"], "PASS")
        self.assertEqual(data["files_checked"], 9)
        self.assertEqual(data["passed_files"], 9)
        self.assertEqual(data["p0_findings"], 0)


    def test_parallel_jobs_matches_serial_json_and_order(self) -> None:
        # Write files in reverse-sorted order with a mix of passing and failing headers
        names = [
            "z_proto_gfx1101.cuh",
            "m_proto_gfx1101.cuh",
            "a_proto_gfx1101.cuh",
            "c_broken_gfx1101.cuh",
        ]
        for idx, name in enumerate(names):
            if "broken" in name:
                self._write_cuh(name, CLEAN_CUH.replace("#pragma once", "// missing"))
            else:
                self._write_cuh(
                    name,
                    CLEAN_CUH.replace("STRATA_RX7800XT_SAMPLE_PROTO", f"STRATA_RX7800XT_SAMPLE_P{idx}"),
                )

        base_args = ["--dir", str(self.root), "--json"]
        if shutil.which("g++") is not None:
            base_args.append("--check-syntax")

        code_serial, out_serial, err_serial = self._run_cli(*base_args, "--jobs", "1")
        code_par, out_par, err_par = self._run_cli(*base_args, "--jobs", "4")
        code_def, out_def, err_def = self._run_cli(*base_args)

        self.assertEqual(code_serial, 1, err_serial)
        self.assertEqual(code_par, code_serial, err_par)
        self.assertEqual(code_def, code_serial, err_def)
        self.assertEqual(json.loads(out_par), json.loads(out_serial))
        self.assertEqual(json.loads(out_def), json.loads(out_serial))
        expected_order = sorted(names)
        actual_order = [r["name"] for r in json.loads(out_par)["results"]]
        self.assertEqual(actual_order, expected_order)

    def test_invalid_jobs_value_fails_arg_parse(self) -> None:
        with mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                vhp.main(["--dir", str(self.root), "--jobs", "0"])
        self.assertNotEqual(ctx.exception.code, 0)


class CiHardwareFreeParallelAndChangedOnlyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import importlib.util

        ci_path = TOOLS_DIR / "ci_hardware_free_all.py"
        spec = importlib.util.spec_from_file_location("ci_hardware_free_all_s3", ci_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        cls.ci = mod

    def _create_stub_repo(self, root: Path) -> None:
        try:
            from test_ci_hardware_free_all import extend_stub_with_required_gates
        except ModuleNotFoundError:
            from tests.test_ci_hardware_free_all import extend_stub_with_required_gates
        tools_dir = root / "tools"
        patches_dir = tools_dir / "patches" / "hip_prototypes"
        patches_dir.mkdir(parents=True, exist_ok=True)
        (patches_dir / "dummy.cuh").write_text("#pragma once\n", encoding="utf-8")
        extend_stub_with_required_gates(root)
        (tools_dir / "verify_hip_prototypes.py").write_text(
            "import json\n"
            "print(json.dumps({'status': 'PASS', 'files_checked': 1, 'passed_files': 1, "
            "'failed_files': 0, 'p0_findings': 0, 'p1_findings': 0, 'p2_findings': 0, "
            "'check_syntax': True, 'directory_violations': []}))\n",
            encoding="utf-8",
        )
        (tools_dir / "audit_rdna3_roofline.py").write_text(
            "import json\n"
            "print(json.dumps({'hardware': {'arch': 'gfx1101'}, "
            "'contexts': {'32K': {}, '256K': {}, '512K': {}}, "
            "'static_audit': {'files_scanned': 1, 'counts': {'P0': 0, 'P1': 0, 'P2': 0}, 'findings': []}}))\n",
            encoding="utf-8",
        )
        (tools_dir / "vram_ram_packer_512k.py").write_text(
            "import json\n"
            "print(json.dumps({'ok': True, 'target_hardware': {'strict_zero_ssd': True}, "
            "'summary': {'evaluated_candidates': 9, 'feasible_candidates': 3}, "
            "'recommended': {'feasible': True, 'zero_ssd_ok': True, "
            "'config': {'model_quant': 'IQ3_XXS', 'ple_quant': 'Q4', 'kv_format': 'Block-GTQ 3.5b'}, "
            "'vram': {'total_vram_mib': 13500.0}, 'ram': {'free_ram_gib': 9.2}, "
            "'moe_pin': {'residency_pct': 98.5}}}))\n",
            encoding="utf-8",
        )
        (tools_dir / "frontier_200b_benchmark_gate.py").write_text(
            "import json\n"
            "print(json.dumps({'passed': True, "
            "'pareto': {'passed': True, 'candidate_name': 'Strata-Test', "
            "'candidate_on_pareto_frontier': True, 'strictly_dominates': ['A', 'B']}, "
            "'thinking_reduction_gate': {'passed': True, 'thinking_reduction_ratio': 0.60, "
            "'effective_intelligence_speedup': 1.85}}))\n",
            encoding="utf-8",
        )
        (tools_dir / "spec_curvek_sam.py").write_text(
            "import json\n"
            "print(json.dumps({'mtp_ref': 'e45bb952', 'fr_spec_48k_mib': 56.62, "
            "'mall_budget_mib': 64, 'warm_state_lut_bytes': 448, 'auto_sam_budget_mib': 16, "
            "'auto_sam_initial_bytes': 800096, "
            "'phase_decisions': {'JA_ANSWER': {'k_opt': 3, 'verify_width': 4, 'tokens_per_s': 420.0}}}))\n",
            encoding="utf-8",
        )

    def test_parallel_unittest_gate_handles_empty_modules_but_not_an_empty_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = root / "tests"
            tests.mkdir()
            (tests / "test_pytest_only.py").write_text("def test_one(): pass\n")
            (tests / "test_empty.py").touch()
            self.assertFalse(self.ci.run_python_unittests_gate(root, jobs=2).ok)
            (tests / "test_unittest.py").write_text(
                "import unittest\nclass Checks(unittest.TestCase):\n"
                "    def test_one(self): self.assertEqual(1, 1)\n")
            result = self.ci.run_python_unittests_gate(root, jobs=2)
            self.assertTrue(result.ok, result.message)
            self.assertEqual(result.metrics["tests_ran"], 1)

    def test_parallel_and_serial_preserve_deterministic_gate_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._create_stub_repo(root)
            rep_serial = self.ci.run_all_gates(root, quick=True, jobs=1)
            rep_parallel = self.ci.run_all_gates(root, quick=True, jobs=4)

            self.assertEqual(rep_serial["status"], "PASS")
            self.assertEqual(rep_parallel["status"], "PASS")
            self.assertEqual(rep_serial["mode"]["jobs"], 1)
            self.assertEqual(rep_parallel["mode"]["jobs"], 4)
            self.assertEqual(
                [g["id"] for g in rep_serial["gates"]],
                [g["id"] for g in rep_parallel["gates"]],
            )
            self.assertEqual(
                [g["status"] for g in rep_serial["gates"]],
                [g["status"] for g in rep_parallel["gates"]],
            )

    @unittest.skipUnless(shutil.which("git") is not None, "git required for --changed-only test")
    def test_changed_only_skips_unrelated_and_always_runs_untouched_dirs(self) -> None:
        import subprocess

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"STRATA_CI_BASE_SHA": ""}):
            root = Path(tmp)
            self._create_stub_repo(root)

            def git(*args: str) -> None:
                subprocess.run(
                    [
                        "git",
                        "-c",
                        "user.name=Fixture",
                        "-c",
                        "user.email=fixture@example.invalid",
                        "-c",
                        "commit.gpgsign=false",
                        *args,
                    ],
                    cwd=root,
                    capture_output=True,
                    check=True,
                )

            git("init", "-q")
            git("add", ".")
            git("commit", "-qm", "init")

            # Clean tree: only untouched_dirs runs; all others are SKIPPED (unchanged)
            rep_clean = self.ci.run_all_gates(root, quick=True, changed_only=True, jobs=4)
            self.assertEqual(rep_clean["status"], "PASS")
            self.assertTrue(rep_clean["mode"]["changed_only"])
            by_id = {g["id"]: g for g in rep_clean["gates"]}
            self.assertEqual(by_id["untouched_dirs"]["status"], "PASS")
            for gid in ("hip_prototypes", "rdna3_roofline", "vram_ram_packer_512k", "frontier_200b_gate", "spec_curvek_sam"):
                self.assertEqual(by_id[gid]["status"], "SKIPPED")
                self.assertEqual(by_id[gid]["message"], "SKIPPED (unchanged)")

            # Modify only tools/spec_curvek_sam.py -> spec_curvek_sam + untouched_dirs run
            spec_file = root / "tools" / "spec_curvek_sam.py"
            spec_file.write_text(spec_file.read_text(encoding="utf-8") + "# touched\n", encoding="utf-8")
            rep_mod = self.ci.run_all_gates(root, quick=True, changed_only=True, jobs=4)
            self.assertEqual(rep_mod["status"], "PASS")
            by_id_mod = {g["id"]: g for g in rep_mod["gates"]}
            self.assertEqual(by_id_mod["untouched_dirs"]["status"], "PASS")
            self.assertEqual(by_id_mod["spec_curvek_sam"]["status"], "PASS")
            self.assertEqual(by_id_mod["hip_prototypes"]["status"], "SKIPPED")
            self.assertEqual(by_id_mod["hip_prototypes"]["message"], "SKIPPED (unchanged)")
            self.assertEqual(by_id_mod["frontier_200b_gate"]["status"], "SKIPPED")
            self.assertEqual(by_id_mod["frontier_200b_gate"]["message"], "SKIPPED (unchanged)")


if __name__ == "__main__":
    unittest.main()
