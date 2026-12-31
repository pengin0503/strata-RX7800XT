#!/usr/bin/env python3
"""Unit tests for tools/ci_hardware_free_all.py."""
from __future__ import annotations

import importlib.util
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "tools" / "ci_hardware_free_all.py"


EXPECTED_GATE_IDS = (
    "hip_prototypes",
    "rdna3_roofline",
    "vram_ram_packer_512k",
    "frontier_200b_gate",
    "spec_curvek_sam",
    "untouched_dirs",
    "glimmer_static_boundaries",
    "universal_packer_tests",
    "day0_eval_harness_tests",
    "streaming_gap_gate",
    "qwen4_rx7800xt_recipe_gate",
    "rdna3_elf_scr_audit_gate",
    # Gates added in the KFD Wave A-D / Next-Gen / Lean 4 expansion (2a76d38+).
    "kfd_wave_abcd_ports_cpp",
    "kfd_wave_ports_lean_proofs",
    "dual_gpu_hetero_lean_proofs",
    "hetero_2gpu_lean_proofs",
    "nextgen_static_parity",
    "kfd_unified_bench_self_test",
    "gen_hsaco_metadata_self_test",
    "python_unittests",
    "node_esm_tests",
)

REQUIRED_TOP_LEVEL_KEYS = {
    "schema_version",
    "status",
    "ok",
    "repo_root",
    "mode",
    "elapsed_ms",
    "summary",
    "gates",
}

REQUIRED_SUMMARY_KEYS = {
    "total",
    "passed",
    "failed",
    "skipped",
    "missing_gates",
}

REQUIRED_GATE_KEYS = {
    "id",
    "name",
    "required",
    "status",
    "ok",
    "error_code",
    "returncode",
    "elapsed_ms",
    "command",
    "message",
    "metrics",
    "errors",
}


def _load_orchestrator_module():
    spec = importlib.util.spec_from_file_location("ci_hardware_free_all", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def extend_stub_with_required_gates(root: Path) -> None:
    """Files and tiny subprocess fixtures for the newer required gates."""
    mod = _load_orchestrator_module()
    for rel in mod.GLIMMER_STATIC_TARGET_FILES:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("// fixture\n", encoding="utf-8")

    def _lean_fixture(rel: str, min_theorems: int) -> None:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f"theorem t{i} : True := True.intro\n" for i in range(min_theorems)), encoding="utf-8")

    _lean_fixture(mod.LEAN_PROOFS_REL_PATH, mod.MIN_LEAN_THEOREMS)
    for suffix in range(47, 60):
        _lean_fixture(
            getattr(mod, f"S11P{suffix}_LEAN_PROOFS_REL_PATH"),
            getattr(mod, f"MIN_S11P{suffix}_LEAN_THEOREMS"),
        )
    for rel in (
        "proofs/lean/StrataKfdWavePortsProofs.lean",
        "proofs/lean/StrataDualGpuHeteroProofs.lean",
        "proofs/lean/StrataHetero2GpuProofs.lean",
    ):
        _lean_fixture(rel, 1)
    for name in ("streaming_gap_gate.py", "qwen4_rx7800xt_recipe_bench.py", "rdna3_elf_scr_audit.py"):
        (root / "tools" / name).write_text("import sys\nassert sys.argv[1:] == ['--self-test']\nprint('PASS')\n")
    (root / "tools" / "kfd_unified_bench.py").write_text(
        "import sys\nassert sys.argv[1:] == ['--self-test']\nprint('PASS')\n", encoding="utf-8"
    )
    for helper in ("check_lean_proofs.py", "verify_all_lean_proofs.py"):
        (root / "tools" / helper).write_text(
            (SCRIPT_PATH.parent / helper).read_text(encoding="utf-8"), encoding="utf-8"
        )
    gen_hsaco = root / "engine/src/kfd_native/tools/gen_hsaco_metadata.py"
    gen_hsaco.parent.mkdir(parents=True, exist_ok=True)
    gen_hsaco.write_text("import sys\nassert sys.argv[1:] == ['--self-test']\nprint('PASS')\n", encoding="utf-8")
    cpp_fixture = root / "engine/src/kfd_native/tests/test_kfd_wave_abcd_ports.cpp"
    cpp_fixture.parent.mkdir(parents=True, exist_ok=True)
    wire = root / "engine/include/strata/common/gguf_wire.hpp"
    wire.parent.mkdir(parents=True, exist_ok=True)
    wire.write_text("#pragma once\n", encoding="utf-8")
    cpp_fixture.write_text('#include "strata/common/gguf_wire.hpp"\nint main() { return 0; }\n', encoding="utf-8")

    hip_dir = root / "engine/src/glimmer/hip"
    hip_dir.mkdir(parents=True, exist_ok=True)
    nextgen_headers = {
        "glimmer_mx_q8k_gfx1101.hpp": "static_assert(sizeof(MxQ8KBlock256) == 272);\n",
        "glimmer_pf64_fa2_cuboid_gfx1101.hpp": "static_assert(kFa2LdsTotalBytes <= 32768u);\n",
        "glimmer_tree32_lockstep_gfx1101.hpp": (
            "static_assert(kLdsIq3sTotalBytes <= 32768u);\n"
            "static_assert(kLdsIq3xxsTotalBytes <= 32768u);\n"
        ),
        "glimmer_wmma_gqa16_verify_gfx1101.hpp": "static_assert(kTotalLdsBytes <= 32768u);\n",
    }
    for name, guard in nextgen_headers.items():
        (hip_dir / name).write_text(guard, encoding="utf-8")
    launchers = (
        "launch_nextgen_mx_q8k_quantize_f32",
        "launch_nextgen_wmma_gqa16_verify",
        "launch_nextgen_build_cuboid_pages16",
        "launch_nextgen_pf64_fa2_cuboid_prefill",
        "launch_nextgen_tree32_lockstep_splitrow_f16",
    )
    (hip_dir / "glimmer_dflash2_gfx1101.hip").write_text(
        "".join(f"void {name}();\n" for name in launchers), encoding="utf-8"
    )
    kfd_dir = root / "engine/src/kfd_native"
    (kfd_dir / "kfd_reasoning_guard.hpp").write_text(
        "reserve_tokens = 384;\n"
        "std::array<int32_t, 6> kNormalBridge;\n"
        "std::array<int32_t, 4> kToolBridge;\n",
        encoding="utf-8",
    )
    (kfd_dir / "strata_glimmer_kfd.cpp").write_text("MuseReasoningGuard reasoning_guard;\n", encoding="utf-8")


def _create_stub_passing_repo(root: Path) -> None:
    """Create a minimal synthetic repo where all 5 gate scripts return valid passing JSON."""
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


class TestCiHardwareFreeAll(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_orchestrator_module()

    def test_glimmer_empty_register_constraint_emits_no_instruction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_stub_passing_repo(root)
            rel = self.mod.GLIMMER_STATIC_TARGET_FILES[0]
            path = root / rel
            for code, ok in (
                ('asm("" : "+v"(packed));', True),
                ('asm("s_nop 0" : "+v"(packed));', False),
                ('asm("" "s_nop 0" : "+v"(packed));', False),
                ('asm("" : "+v"(packed) : : "memory");', False),
                ('asm("" : "+v"(packed));\nasm("s_nop 0");', False),
            ):
                with self.subTest(code=code):
                    path.write_text(code + "\n", encoding="utf-8")
                    gate = self.mod.run_glimmer_static_boundaries_gate(root)
                    self.assertEqual(gate.metrics["file_stats"][rel]["inline_asm"] == 0, ok)

    def test_invalid_numeric_and_ambiguous_json_fail_closed(self):
        for s in ('{"x": NaN}', '{"x": 1e400}', '{"x": -Infinity}',
                  '{"status":"FAIL","status":"PASS"}', '{"v":{"x":1,"x":2}}',
                  '{"v":' + '1' * 5000 + '}'):
            with self.subTest(sample=s[:50]):
                data, err = self.mod._parse_json_stdout(s)
                self.assertIsNone(data)
                self.assertTrue(err)

    def test_hardware_gate_receipts_need_real_counts_and_typed_outcomes(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_stub_passing_repo(root)
            for gate, script, changes in (
                (self.mod.run_hip_prototypes_gate, "verify_hip_prototypes",
                 {"files_checked": [0, None, 3], "passed_files": [0], "failed_files": [-1],
                  "check_syntax": [False], "p0_findings": [True, -1, .25, None],
                  "directory_violations": [["error"], None], "tier_counts": [{"S": 2}]}),
                (self.mod.run_rdna3_roofline_gate, "audit_rdna3_roofline",
                 {"static_audit.files_scanned": [0, None], "static_audit.counts.P1": [-2],
                  "static_audit.counts.P0": [.5], "contexts.32K": [None]}),
                (self.mod.run_vram_ram_packer_gate, "vram_ram_packer_512k",
                 {"ok": ["false", 1], "target_hardware.strict_zero_ssd": ["false"],
                  "recommended.vram.total_vram_mib": [None, False, -20, 0],
                  "recommended.moe_pin.residency_pct": [101, -1, None],
                  "summary.feasible_candidates": [0, 12, 4.5], "recommended.feasible": ["false"],
                  "recommended.zero_ssd_ok": ["false"]}),
                (self.mod.run_frontier_200b_gate, "frontier_200b_benchmark_gate",
                 {"passed": ["false"], "pareto.candidate_on_pareto_frontier": [1],
                  "pareto.passed": ["false"], "thinking_reduction_gate.passed": ["false"],
                  "thinking_reduction_gate.thinking_reduction_ratio": [1.5, True],
                  "thinking_reduction_gate.effective_intelligence_speedup": [-1, False]}),
                (self.mod.run_spec_curvek_sam_gate, "spec_curvek_sam",
                 {"warm_state_lut_bytes": [448.1], "auto_sam_initial_bytes": [-4, None, .1],
                  "phase_decisions.JA_ANSWER.k_opt": [3.25],
                  "phase_decisions.JA_ANSWER.verify_width": [4.25],
                  "phase_decisions.JA_ANSWER.tokens_per_s": [True]}),
            ):
                good = subprocess.check_output([sys.executable, str(root / "tools" / (script + ".py"))])
                self.assertTrue(gate(root).ok)
                for path, values in changes.items():
                    for value in values:
                        payload = obj = json.loads(good)
                        *parents, name = path.split(".")
                        for key in parents:
                            obj = obj[key]
                        if value is None:
                            del obj[name]
                        else:
                            obj[name] = value
                        with self.subTest(script=script, path=path, value=value), patch.object(
                            self.mod, "_run_subprocess", return_value=(0, json.dumps(payload), "", 0., None)
                        ):
                            self.assertFalse(gate(root).ok)

    def test_failed_footer_with_zero_exit_is_not_green(self):
        for footer in ("FAILED (unexpected successes=1)", "FAILED (errors=1)", "OK (failures=1)"):
            with self.subTest(footer=footer):
                gate = self.mod._finalize_unittest_result(
                    "python", "Python", 0, "", "Ran 3 tests in 1s\n\n" + footer, 10., ["test"], {},
                    lambda _: "passed", lambda *_: "failed",
                )
                self.assertFalse(gate.ok)

    def test_unittest_footer_ignores_embedded_counts(self) -> None:
        log = (
            "inner: Ran 666 tests (skipped=19, errors=14)\n"
            "Ran 6 tests in 0.200s\n\nOK (skipped=2)\n"
        )
        self.assertEqual(
            self.mod._parse_unittest_counts(log),
            {"tests_ran": 6, "failures": 0, "errors": 0, "skipped": 2},
        )

    def test_expected_failures_never_overwrite_actual_unittest_failures(self) -> None:
        for footer, failures, errors, skipped in (
            ("FAILED (failures=4, skipped=18, expected failures=9)", 4, 0, 18),
            ("FAILED (errors=2, expected failures=9, unexpected successes=1)", 0, 2, 0),
            ("OK (skipped=18, expected failures=9)", 0, 0, 18),
            ("OK (expected failures=9)", 0, 0, 0),
            ("OK", 0, 0, 0),
        ):
            with self.subTest(footer=footer):
                counts = self.mod._parse_unittest_counts(f"Ran 50 tests in 1.0s\n\n{footer}\n")
                self.assertEqual(counts, {"tests_ran": 50, "failures": failures,
                                          "errors": errors, "skipped": skipped})

    def test_empty_or_all_skipped_unittest_does_not_pass(self) -> None:
        for footer in ("Ran 0 tests in 0.000s\n\nOK\n",
                       "Ran 1 test in 0.000s\n\nOK (skipped=1)\n", ""):
            with self.subTest(footer=footer):
                gate = self.mod._finalize_unittest_result(
                    "python", "Python", 0, "", footer, 10.0, ["test"], {},
                    lambda _: "passed", lambda *_: "failed",
                )
                self.assertEqual(gate.status, "FAIL")
                self.assertEqual(gate.error_code, "NO_TESTS_EXECUTED")

    def test_long_test_output_keeps_early_failure_and_final_counts(self) -> None:
        import io
        # Exceptions occur at the start of the test report, counts at the end.
        out = []
        self.mod._read_stream_bounded(
            io.BytesIO(b"first failure\n" + b"x" * 200 + b"\nRan 6 tests in 1.000s\n\nFAILED (failures=1)\n"),
            120, out,
        )
        self.assertIn(b"first failure", out[0])
        self.assertIn(b"FAILED (failures=1)", out[0])
        self.assertIn(b"truncated", out[0])
        self.assertEqual(self.mod._parse_unittest_counts(out[0].decode())["tests_ran"], 6)

    @unittest.skipUnless(shutil.which("bash"), "bash is required to check the CI fan-in")
    def test_hardware_free_workflow_parallel_branches_fail_closed(self) -> None:
        workflow = SCRIPT_PATH.parents[1] / ".github" / "workflows" / "hardware-free-tests.yml"
        yml = workflow.read_text(encoding="utf-8")
        self.assertIn("    needs: [host-python, host-cmake, host-sanitizers, swift-campaign-tests]\n", yml)
        self.assertIn("    if: ${{ always() }}\n", yml)
        self.assertIn("name: Shell, Python, C++ ASan/UBSan & Schema Checks", yml)
        branches = dict((k, body) for k, body in re.findall(
            r"(?ms)^  ([a-z-]+):\n(.*?)(?=^  [a-z-]+:\n|\Z)", yml))
        for job, contract in (
            ("swift-campaign-tests", "tools.test_bench_swift_q4lite"),
            ("host-python", "unittest discover -s tests -p 'test_*.py' -v"),
            ("host-cmake", "ctest --test-dir"),
            ("host-sanitizers", "bash tools/run_hardware_free_sanitizers.sh"),
        ):
            self.assertIn(contract, branches[job])
            self.assertNotIn("needs:", branches[job])
        self.assertNotIn("unittest discover -s tests", branches["swift-campaign-tests"])
        self.assertEqual(yml.count("unittest discover -s tests"), 1)
        runner = SCRIPT_PATH.with_name("run_hardware_free_sanitizers.sh").read_text(encoding="utf-8")
        self.assertIn("-fsanitize=address,undefined", runner)
        self.assertIn("-fno-sanitize-recover=undefined", runner)
        gate = branches["hardware-free-tests"]
        marker = "      - name: Require all isolated checks\n"
        self.assertIn(marker, gate)
        body = gate.split(marker, 1)[1].split("        run: |\n", 1)[1].split("\n      - ", 1)[0]
        shell = "\n".join(line[10:] for line in body.splitlines())
        self.assertIn("SWIFT_CAMPAIGN: ${{ needs.swift-campaign-tests.result }}", gate)
        names = ("SWIFT_CAMPAIGN", "HOST_PYTHON", "HOST_CMAKE", "HOST_SANITIZERS")
        for name in names:
            for outcome in ("failure", "cancelled", "skipped", ""):
                env = dict(os.environ, **dict.fromkeys(names, "success"))
                env[name] = outcome
                self.assertNotEqual(subprocess.run(["bash", "-e", "-c", shell], env=env,
                                                  capture_output=True).returncode, 0)
        env = dict(os.environ, **dict.fromkeys(names, "success"))
        self.assertEqual(subprocess.run(["bash", "-e", "-c", shell], env=env,
                                       capture_output=True).returncode, 0)

    @unittest.skipUnless(shutil.which("bash"), "bash is required to check the CI shell step")
    def test_ci_checks_every_shell_script(self) -> None:
        workflow = SCRIPT_PATH.parents[1] / ".github" / "workflows" / "hardware-free-tests.yml"
        rest = workflow.read_text(encoding="utf-8").split("      - name: Check shell script syntax\n", 1)[1]
        run_line = rest.splitlines()[0].removeprefix("        run: ")
        if run_line == "|":
            steps = rest.splitlines()[1:]
            run_line = "\n".join(line[10:] for line in steps[:next(
                i for i, line in enumerate(steps) if line.strip() and not line.startswith(" " * 10)
            )])
        with tempfile.TemporaryDirectory() as tmp:
            tools = Path(tmp) / "tools"
            tools.mkdir()
            first = tools / "a.sh"
            last = tools / "z utility.sh"
            first.write_text("echo ok\n", encoding="utf-8")
            last.write_text("if broken\n", encoding="utf-8")
            clean_env = {k: v for k, v in os.environ.items() if k != "BASH_ENV"}
            proc = subprocess.run(["bash", "-e", "-c", run_line], cwd=tmp, env=clean_env, capture_output=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(b"z utility.sh", proc.stderr)
            last.write_text("echo also-ok\n", encoding="utf-8")
            self.assertEqual(subprocess.run(["bash", "-e", "-c", run_line], cwd=tmp, env=clean_env).returncode, 0)

    def test_ci_check_jobs_reject_not_run_steps(self) -> None:
        workflow = SCRIPT_PATH.parents[1] / ".github" / "workflows" / "check.yml"
        launchers = [line.strip() for line in workflow.read_text(encoding="utf-8").splitlines()
                     if line.strip().startswith("run: python tools/check --only ")]
        self.assertGreaterEqual(len(launchers), 3)
        for launch in launchers:
            self.assertIn("--strict", launch.split())
        # Keep manual cross-platform checks permissive, but exercise the strict
        # invocation used by CI with its required toolchain missing.
        import os
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH.parent / "check"), "--only", "cmake-cpu", "--strict"],
            env={**os.environ, "PATH": ""}, capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn("NOT RUN", proc.stdout)

    def test_python_cache_requirements_globs_exist(self) -> None:
        root = SCRIPT_PATH.parents[1]
        workflow = root / ".github" / "workflows" / "check.yml"
        globs = [line.split(": ", 1)[1] for line in
                 workflow.read_text(encoding="utf-8").splitlines()
                 if line.strip().startswith("cache-dependency-path: ") and "requirements" in line]
        self.assertEqual(len(globs), 3)
        for pattern in globs:
            self.assertIn(root / "terminal/requirements.txt", set(root.glob(pattern)))

    @unittest.skipUnless(shutil.which("git"), "git required for committed-scope check")
    def test_native_source_changes_are_allowed_before_and_after_commit(self) -> None:
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"STRATA_CI_BASE_SHA": ""}):
            repo = Path(tmp)
            def git(*args: str) -> None:
                subprocess.run(
                    ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                     "-c", "commit.gpgsign=false", *args], cwd=repo, capture_output=True, check=True,
                )
            git("init", "-q")
            git("commit", "--allow-empty", "-qm", "baseline")
            git("update-ref", "refs/remotes/origin/rx7800xt-opt", "HEAD")
            for module, expected in (("split", "PASS"), ("inkling2", "PASS"), ("mix", "PASS")):
                path = repo / "engine" / "src" / module / "fixture.txt"
                path.parent.mkdir(parents=True)
                path.write_text("standalone maintenance", encoding="utf-8")
                self.assertTrue(self.mod.run_untouched_dirs_gate(repo).ok)
                git("add", ".")
                self.assertTrue(self.mod.run_untouched_dirs_gate(repo).ok)
                git("commit", "-qm", module)
                result = self.mod.run_untouched_dirs_gate(repo)
                self.assertEqual(result.status, expected, result.message)

    def _assert_valid_schema(self, payload: dict) -> None:
        self.assertTrue(REQUIRED_TOP_LEVEL_KEYS.issubset(payload.keys()))
        self.assertEqual(payload["schema_version"], "1.0")
        self.assertIn(payload["status"], ("PASS", "FAIL"))
        self.assertIsInstance(payload["ok"], bool)
        self.assertEqual(payload["status"] == "PASS", payload["ok"])
        self.assertIsInstance(payload["elapsed_ms"], (int, float))
        self.assertIsInstance(payload["mode"], dict)
        self.assertIn("quick", payload["mode"])
        self.assertIn("strict", payload["mode"])

        summary = payload["summary"]
        self.assertTrue(REQUIRED_SUMMARY_KEYS.issubset(summary.keys()))
        self.assertEqual(
            summary["passed"] + summary["failed"] + summary["skipped"],
            summary["total"],
        )

        gates = payload["gates"]
        self.assertIsInstance(gates, list)
        self.assertEqual(len(gates), summary["total"])
        for gate in gates:
            self.assertTrue(REQUIRED_GATE_KEYS.issubset(gate.keys()))
            self.assertIn(gate["status"], ("PASS", "FAIL", "SKIPPED"))
            self.assertIsInstance(gate["ok"], bool)
            self.assertIsInstance(gate["command"], list)
            self.assertIsInstance(gate["metrics"], dict)
            self.assertIsInstance(gate["errors"], list)

    def _stage(self):
        # Exercise the complete gate contract without depending on another
        # developer's /tmp checkout or recursively running the enclosing suite.
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        _create_stub_passing_repo(root)
        for filename in ("test_universal_rx7800xt_packer.py", "test_day0_universal_eval_harness.py"):
            (root / "tools" / filename).write_text(
                "import unittest\nclass Smoke(unittest.TestCase):\n    def test_ok(self): pass\n")
        return root

    def test_end_to_end_quick_json_on_stage_repo(self) -> None:
        proc = _run_cli("--repo-root", str(self._stage()), "--quick", "--json")
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
        payload = json.loads(proc.stdout)
        self._assert_valid_schema(payload)

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["status"], "PASS")
        self.assertTrue(payload["mode"]["quick"])
        self.assertFalse(payload["mode"]["strict"])

        gate_ids = tuple(g["id"] for g in payload["gates"])
        self.assertEqual(gate_ids, EXPECTED_GATE_IDS)

        by_id = {g["id"]: g for g in payload["gates"]}
        for required_id in EXPECTED_GATE_IDS[:-2]:
            self.assertEqual(by_id[required_id]["status"], "PASS", msg=f"{required_id} failed")
            self.assertTrue(by_id[required_id]["ok"])
        self.assertEqual(by_id["python_unittests"]["status"], "SKIPPED")
        self.assertEqual(by_id["node_esm_tests"]["status"], "SKIPPED")
        self.assertEqual(payload["summary"]["passed"], len(EXPECTED_GATE_IDS) - 2)
        self.assertEqual(payload["summary"]["failed"], 0)
        self.assertEqual(payload["summary"]["skipped"], 2)
        self.assertEqual(payload["summary"]["missing_gates"], 0)

    def test_end_to_end_quick_strict_json_on_stage_repo(self) -> None:
        proc = _run_cli("--repo-root", str(self._stage()), "--quick", "--strict", "--json")
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
        payload = json.loads(proc.stdout)
        self._assert_valid_schema(payload)
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["mode"]["strict"])
        by_id = {g["id"]: g for g in payload["gates"]}
        self.assertIn("--require-all-9", by_id["hip_prototypes"]["command"])
        self.assertIn("--require-dominate-all", by_id["frontier_200b_gate"]["command"])
        self.assertEqual(by_id["rdna3_roofline"]["metrics"]["fail_on"], "P1")

    def test_human_readable_output_and_pass_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_stub_passing_repo(root)
            proc = _run_cli("--repo-root", str(root), "--quick")
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            self.assertIn("Unified Hardware-Free CI Verification", proc.stdout)
            self.assertIn("Status: PASS", proc.stdout)
            self.assertIn("hip_prototypes", proc.stdout)
            self.assertIn("untouched_dirs", proc.stdout)

    def test_missing_single_gate_detected_and_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_stub_passing_repo(root)
            (root / "tools" / "spec_curvek_sam.py").unlink()

            proc = _run_cli("--repo-root", str(root), "--quick", "--json")
            self.assertEqual(proc.returncode, 1)
            payload = json.loads(proc.stdout)
            self._assert_valid_schema(payload)
            self.assertFalse(payload["ok"])
            self.assertEqual(payload["status"], "FAIL")
            self.assertEqual(payload["summary"]["missing_gates"], 1)
            self.assertEqual(payload["summary"]["failed"], 1)

            by_id = {g["id"]: g for g in payload["gates"]}
            self.assertEqual(by_id["spec_curvek_sam"]["status"], "FAIL")
            self.assertEqual(by_id["spec_curvek_sam"]["error_code"], "MISSING_GATE_SCRIPT")
            self.assertEqual(by_id["hip_prototypes"]["status"], "PASS")

    def test_all_gates_missing_in_empty_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc = _run_cli("--repo-root", str(root), "--quick", "--json")
            self.assertEqual(proc.returncode, 1)
            payload = json.loads(proc.stdout)
            self._assert_valid_schema(payload)
            self.assertFalse(payload["ok"])
            # 8 original + 6 KFD/Lean self-test scripts added by 2a76d38+ (14 total);
            # untouched_dirs passes and glimmer/nextgen fail static checks without missing scripts.
            self.assertEqual(payload["summary"]["missing_gates"], 14)
            self.assertEqual(payload["summary"]["failed"], 16)
            # untouched_dirs still passes in an empty overlay
            by_id = {g["id"]: g for g in payload["gates"]}
            self.assertEqual(by_id["untouched_dirs"]["status"], "PASS")

    def test_nonexistent_repo_root_fails_cleanly(self) -> None:
        missing_root = Path("/tmp/nonexistent_strata_repo_r32_t4_xyz")
        proc = _run_cli("--repo-root", str(missing_root), "--quick", "--json")
        self.assertEqual(proc.returncode, 1)
        payload = json.loads(proc.stdout)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["status"], "FAIL")
        self.assertIn("error", payload)

    def test_source_archive_is_not_a_forbidden_engine_overlay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "engine/src/split").mkdir(parents=True)
            (root / "engine/src/split/model.cpp").write_text("source")
            self.assertTrue(self.mod.run_untouched_dirs_gate(root).ok)

    def test_saved_patch_may_change_engine_but_not_remove_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            patch = root / "tools/patches/changes.patch"
            patch.parent.mkdir(parents=True)
            patch.write_text("--- a/engine/src/inkling2/model.cpp\n+++ b/engine/src/inkling2/model.cpp\n@@ -1 +1 @@\n-old\n+new\n")
            self.assertTrue(self.mod.run_untouched_dirs_gate(root).ok)
            for change in ("--- a/PROGRESS.md\n+++ /dev/null\n@@ -1 +0,0 @@\n-old\n",
                           'rename from "docs/research/with spaces.md"\nrename to notes.md\n',
                           "diff --git a/docs/bench-results/log.raw b/docs/bench-results/log.raw\ndeleted file mode 100644\n"):
                patch.write_text(change)
                result = self.mod.run_untouched_dirs_gate(root)
                self.assertFalse(result.ok, change)
                self.assertEqual(result.error_code, "UNTOUCHED_DIR_VIOLATION")

    @unittest.skipUnless(shutil.which("git"), "requires Git")
    def test_evidence_deletions_in_index_worktree_and_event_commits(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"STRATA_CI_BASE_SHA": ""}):
            root = Path(tmp)
            def git(*args):
                return subprocess.check_output(["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                      "-c", "commit.gpgsign=false", *args], cwd=root).decode().strip()
            git("init", "-q")
            names = ["PROGRESS.md", "docs/history/日本語\nlog.md", "docs/bench-results/board.bin", "docs/research/design.md"]
            for idx, n in enumerate(names):
                path = root / n
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_text(str(idx))
            git("add", ".")
            git("commit", "-qm", "evidence")
            base = git("rev-parse", "HEAD")
            # An ordinary edit is allowed; renamed-away and deleted evidence is not.
            (root / names[0]).write_text("append")
            self.assertTrue(self.mod.run_untouched_dirs_gate(root).ok)
            for n in names:
                (root / n).unlink()
                self.assertFalse(self.mod.run_untouched_dirs_gate(root).ok, n)
                git("add", "-u")
                (root / n).write_text("untracked replacement")
                self.assertFalse(self.mod.run_untouched_dirs_gate(root).ok, n)
                git("restore", "--source=HEAD", "--staged", "--worktree", "--", n)
            git("mv", names[1], "moved.md")
            git("commit", "-qm", "move evidence")
            with patch.dict(os.environ, {"STRATA_CI_BASE_SHA": base}):
                self.assertFalse(self.mod.run_untouched_dirs_gate(root).ok)
            with patch.dict(os.environ, {"STRATA_CI_BASE_SHA": "f" * 40}):
                self.assertFalse(self.mod.run_untouched_dirs_gate(root).ok)
            with patch.dict(os.environ, {"STRATA_CI_BASE_SHA": "--help"}):
                self.assertFalse(self.mod.run_untouched_dirs_gate(root).ok)

    def test_nonzero_exit_and_invalid_json_gate_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_stub_passing_repo(root)
            (root / "tools" / "frontier_200b_benchmark_gate.py").write_text(
                "import sys\nprint('not-json')\nsys.exit(1)\n",
                encoding="utf-8",
            )

            proc = _run_cli("--repo-root", str(root), "--quick", "--json")
            self.assertEqual(proc.returncode, 1)
            payload = json.loads(proc.stdout)
            by_id = {g["id"]: g for g in payload["gates"]}
            self.assertEqual(by_id["frontier_200b_gate"]["status"], "FAIL")
            self.assertEqual(by_id["frontier_200b_gate"]["error_code"], "INVALID_JSON")

    def test_full_mode_executes_python_and_node_tests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_stub_passing_repo(root)
            tests_dir = root / "tests"
            tests_dir.mkdir(parents=True)
            (tests_dir / "test_smoke.py").write_text(
                "import unittest\n"
                "class T(unittest.TestCase):\n"
                "    def test_ok(self):\n"
                "        self.assertEqual(1 + 1, 2)\n",
                encoding="utf-8",
            )
            if shutil.which("node"):
                (tests_dir / "smoke.test.mjs").write_text(
                    "import test from 'node:test';\n"
                    "import assert from 'node:assert/strict';\n"
                    "test('smoke', () => { assert.equal(2 + 2, 4); });\n",
                    encoding="utf-8",
                )

            proc = _run_cli("--repo-root", str(root), "--json")
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            payload = json.loads(proc.stdout)
            self._assert_valid_schema(payload)
            by_id = {g["id"]: g for g in payload["gates"]}
            self.assertEqual(by_id["python_unittests"]["status"], "PASS")
            self.assertEqual(by_id["python_unittests"]["metrics"]["tests_ran"], 1)
            if shutil.which("node"):
                self.assertEqual(by_id["node_esm_tests"]["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
