#!/usr/bin/env python3
"""Deep adversarial invariant audit across tools/*.py, tools/*.sh, configs/, docs/, tests/, and workflows."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
CONFIGS_DIR = REPO_ROOT / "configs"
DOCS_DIR = REPO_ROOT / "docs"
AGY_DOCS_DIR = DOCS_DIR / "agy"
TESTS_DIR = REPO_ROOT / "tests"
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
TOOLS_CI_DIR = TOOLS_DIR / "ci"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import benchmark_record_ledger as ledger  # noqa: E402
import gfx1101_shape_lut_autotuner as lut_tuner  # noqa: E402
import m9_ja_lora_6axis_eval as m9_eval  # noqa: E402
import phase_c_gate_checker as phase_c  # noqa: E402
import track1_ab_evaluator as ab_eval  # noqa: E402


def _iter_top_level_tools() -> list[Path]:
    return sorted(list(TOOLS_DIR.glob("*.py")) + list(TOOLS_DIR.glob("*.sh")))


def _git_file_modes() -> dict[str, str]:
    res = subprocess.run(
        ["git", "ls-files", "--stage", "tools/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    modes: dict[str, str] = {}
    if res.returncode == 0:
        for line in res.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 4:
                modes[parts[3]] = parts[0]
    return modes


class TestStrictZeroSsdOnMixS(unittest.TestCase):
    """Invariant 1: Strict 0-SSD on mix-s across configs and tools."""

    def test_universal_presets_enforce_zero_ssd(self) -> None:
        presets_path = CONFIGS_DIR / "rx7800xt_universal_presets.json"
        data = json.loads(presets_path.read_text(encoding="utf-8"))

        for plat_name, plat in data.get("platforms", {}).items():
            with self.subTest(platform=plat_name):
                self.assertTrue(
                    plat.get("zero_ssd_required"),
                    f"Platform {plat_name} must require zero_ssd_required=true",
                )

        for preset in data.get("presets", []):
            pid = preset.get("preset_id", "<unknown>")
            exp = preset.get("expected_packer", {})
            with self.subTest(preset=pid):
                self.assertTrue(exp.get("zero_ssd_ok"), f"{pid}: expected_packer.zero_ssd_ok is not True")
                self.assertEqual(
                    float(exp.get("ssd_spill_gib", -1.0)),
                    0.0,
                    f"{pid}: expected_packer.ssd_spill_gib must be 0.0",
                )

    def test_mix_s_budget_planner_default_profiles_strict_zero_ssd(self) -> None:
        for os_name in ("windows_11_wddm", "ubuntu_2404_display", "ubuntu_2404_headless"):
            with self.subTest(os_profile=os_name):
                plan = lut_tuner.plan_mix_s_budget(os_name, context_k=128)
                self.assertEqual(plan.model_class, "mix-s")
                self.assertEqual(plan.zero_ssd_status, "0-SSD")
                self.assertFalse(plan.spill_warning)

    def test_track1_and_ledger_reject_zero_ssd_violation(self) -> None:
        rec = {
            "arm": "arm1_test",
            "reference": {"mode": "exact", "all_off": True},
            "env": {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0"},
            "delta_kld": 0.001,
            "vmstat": {"pswpin_delta": 4, "pswpout_delta": 0, "pgmajfault_delta": 0},
        }
        ev = ab_eval.evaluate_record(rec)
        self.assertEqual(ev["verdict"], "REJECT")
        self.assertFalse(ev["gates"]["zero_ssd_ok"])

        led_rec = {
            "spec": "track1_ab_v1",
            "verdict": "PASS",
            "metrics": {"delta_kld": 0.001},
            "gates": {"zero_ssd_ok": False},
            "env": {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0"},
        }
        led_ev = ledger.audit_bundle([(ledger.KIND_TRACK1, led_rec)])
        self.assertEqual(led_ev["verdict"], "REJECT")
        self.assertFalse(led_ev["gates"]["zero_ssd_ok"])


class TestSingleLoraOnlyNoStacking(unittest.TestCase):
    """Invariant 2: Single LoRA only (never stacking LPFchan + OS-Software)."""

    def test_m9_evaluator_rejects_lpfchan_plus_os_software_stacking(self) -> None:
        with self.assertRaises(m9_eval.NoStackingViolationError):
            m9_eval.validate_no_stacking(["LPFchan", "OS-Software"])
        with self.assertRaises(m9_eval.NoStackingViolationError):
            m9_eval.validate_no_stacking(["lpfchan-ja-v1", "os_software_lora"])
        # Single adapter or empty must succeed without raising
        m9_eval.validate_no_stacking(["LPFchan"])
        m9_eval.validate_no_stacking([])

    def test_no_tool_or_config_stacks_lpfchan_and_os_software(self) -> None:
        violations: list[str] = []
        multi_lora_cli_re = re.compile(r"--lora\s+\S+[^\n]*--lora\s+\S+")
        for path in _iter_top_level_tools() + sorted(CONFIGS_DIR.glob("*")):
            if not path.is_file():
                continue
            txt = path.read_text(encoding="utf-8", errors="replace")
            for ln, line in enumerate(txt.splitlines(), 1):
                if multi_lora_cli_re.search(line):
                    violations.append(f"{path.relative_to(REPO_ROOT)}:{ln}: multiple --lora flags")
                if re.search(r"lpfchan", line, re.I) and re.search(r"os[-_]?software", line, re.I):
                    # Allow explicit negative-guard / rejection messages and boolean guard conditions
                    if not re.search(r"(reject|forbid|never|no[-_ ]?stack|violat|^\s*if\s+has_lpfchan)", line, re.I):
                        violations.append(f"{path.relative_to(REPO_ROOT)}:{ln}: stacks LPFchan + OS-Software")
        self.assertEqual(violations, [], f"LoRA stacking violations: {violations}")


class TestOptRocmReadOnlyInvariant(unittest.TestCase):
    """Invariant 3: /opt/rocm read-only invariant across tools/*.py and tools/*.sh."""

    def test_no_tool_modifies_opt_rocm(self) -> None:
        write_re = re.compile(
            r"(?:\b(?:rm|mv|cp|chmod|chown|tee|mkdir|ln|touch|install|sed\s+-i)\b[^\n]*/opt/rocm"
            r"|(?:^|\s|[;&|])(?:>|>>)\s*[^\n]*/opt/rocm)"
        )
        violations: list[str] = []
        for path in _iter_top_level_tools():
            txt = path.read_text(encoding="utf-8", errors="replace")
            for ln, line in enumerate(txt.splitlines(), 1):
                # Ignore only the known non-executable documentation forms.
                if re.match(r'^\s*--rocm-path\s+<dir>\s+ROCm 10\.2 root \(default:', line):
                    continue
                if re.match(r'^\s*"""Resolve active ROCm installation root \(\$ROCM_PATH -> /opt/rocm', line) and line.strip().endswith('"""'):
                    continue
                if write_re.search(line):
                    violations.append(f"{path.relative_to(REPO_ROOT)}:{ln}: {line.strip()}")
        self.assertEqual(violations, [], f"/opt/rocm write violations: {violations}")

    def test_bash_runners_guard_against_opt_rocm_paths(self) -> None:
        guarded_scripts = [
            TOOLS_DIR / "RUN-WITH-GFX1101-COMPUTE-PROFILE.sh",
            TOOLS_DIR / "RUN-ROCPROFV3-GFX1101-M10-M13.sh",
            TOOLS_DIR / "TRACK1-CUMULATIVE-KLD-AND-ZERO-CODE-AB.sh",
        ]
        for script in guarded_scripts:
            with self.subTest(script=script.name):
                txt = script.read_text(encoding="utf-8")
                self.assertIn("/opt/rocm*", txt, f"{script.name} missing /opt/rocm* path guard")


class TestUndervolt1050MvUntouched(unittest.TestCase):
    """Invariant 4: 1050 mV undervolt left untouched."""

    def test_no_tool_writes_pp_od_clk_voltage(self) -> None:
        uv_write_re = re.compile(
            r"(?:(?:>|>>|tee\s+[^\n]*)\s*[^\n]*pp_od_clk_voltage"
            r"|echo\s+[^\n]*>\s*[^\n]*pp_od_clk_voltage)"
        )
        violations: list[str] = []
        for path in _iter_top_level_tools():
            txt = path.read_text(encoding="utf-8", errors="replace")
            for ln, line in enumerate(txt.splitlines(), 1):
                if uv_write_re.search(line):
                    violations.append(f"{path.relative_to(REPO_ROOT)}:{ln}: {line.strip()}")
        self.assertEqual(violations, [], f"pp_od_clk_voltage write violations: {violations}")

    def test_compute_profile_script_preserves_1050mv_undervolt(self) -> None:
        script = TOOLS_DIR / "RUN-WITH-GFX1101-COMPUTE-PROFILE.sh"
        txt = script.read_text(encoding="utf-8")
        self.assertIn("1050 mV", txt)
        self.assertIn("*pp_od_clk_voltage*", txt)


class TestKldAndPrecisionLocks(unittest.TestCase):
    """Invariant 5: cumulative delta_kld <= 0.01, STRATA_HC_Q8=0, STRATA_KV_FP8=0."""

    def test_no_tool_or_config_enables_hc_q8_or_kv_fp8(self) -> None:
        hc_enable_re = re.compile(
            r"""(?:export\s+STRATA_HC_Q8\s*=\s*["']?1["']?(?:\s|$)|["']STRATA_HC_Q8["']\s*:\s*["']?1["']?(?!\d))"""
        )
        kv_enable_re = re.compile(
            r"""(?:export\s+STRATA_KV_FP8\s*=\s*["']?1["']?(?:\s|$)|["']STRATA_KV_FP8["']\s*:\s*["']?1["']?(?!\d))"""
        )
        # Exclude negative test fixtures that intentionally test rejection of STRATA_HC_Q8=1
        allow_negative_tests = {"test_rx7800xt_os_profile_generator.py"}
        negative_fixture_lines = {
            "test_r20_pareto_arm_search.py": {'[exact_arm], extra_env={"STRATA_HC_Q8": "1"}'},
            "test_r22_abba_hardware_runner.py": {'"STRATA_HC_Q8": "1",'},
            "test_rx7800xt_serve_adapter_invariants.py": {
                'base_env={"STRATA_DRIVE_TEMP": "/tmp/forbidden", "STRATA_HC_Q8": "1"},'},
            "test_rx7800xt_serve_vision_images_invariants.py": {
                'base_env={"STRATA_DRIVE_TEMP": "/tmp/bad", "STRATA_HC_Q8": "1", "STRATA_KV_FP8": "1"},'},
            "test_rx7800xt_serve_vram_pacer_invariants.py": {
                '{"STRATA_HC_Q8": "1", "STRATA_KV_FP8": "1", "STRATA_DRIVE_TEMP": "/tmp/bad", "KEEP": "yes"},',
                'vram_ledger.assert_no_forbidden_flags({"STRATA_HC_Q8": "1", "STRATA_KV_FP8": "0"})'},
            "rx7800xt_s11p23_ab_orchestrator.py": {
                '("reject_kv_fp8_1", {"STRATA_KV_FP8": "1"}, {}, "INVARIANT_STRATA_KV_FP8"),',
                '("reject_hc_q8_1", {"STRATA_HC_Q8": "1"}, {}, "INVARIANT_STRATA_HC_Q8"),'},
            "rx7800xt_s11p24_ab_orchestrator.py": {
                '("reject_kv_fp8_1", {"STRATA_KV_FP8": "1"}, {}, "INVARIANT_STRATA_KV_FP8"),',
                '("reject_hc_q8_1", {"STRATA_HC_Q8": "1"}, {}, "INVARIANT_STRATA_HC_Q8"),'},
            "rx7800xt_s11p25_ab_orchestrator.py": {
                '("reject_kv_fp8_1", {"STRATA_KV_FP8": "1"}, {}, "INVARIANT_STRATA_KV_FP8"),',
                '("reject_hc_q8_1", {"STRATA_HC_Q8": "1"}, {}, "INVARIANT_STRATA_HC_Q8"),'},
        }
        violations: list[str] = []
        for path in _iter_top_level_tools() + sorted(CONFIGS_DIR.glob("*")):
            if not path.is_file() or path.name in allow_negative_tests:
                continue
            txt = path.read_text(encoding="utf-8", errors="replace")
            for ln, line in enumerate(txt.splitlines(), 1):
                stripped = line.lstrip()
                if stripped.startswith("#"):
                    continue
                if (path.parent == TOOLS_DIR
                        and line.strip() in negative_fixture_lines.get(path.name, ())):
                    continue
                if hc_enable_re.search(line) or kv_enable_re.search(line):
                    violations.append(f"{path.relative_to(REPO_ROOT)}:{ln}: {line.strip()}")
        self.assertEqual(violations, [], f"Forbidden STRATA_HC_Q8=1 or STRATA_KV_FP8=1: {violations}")

    def test_universal_presets_delta_kld_and_env_locks(self) -> None:
        presets_path = CONFIGS_DIR / "rx7800xt_universal_presets.json"
        data = json.loads(presets_path.read_text(encoding="utf-8"))
        self.assertLessEqual(float(data.get("delta_kld_invariant", 1.0)), 0.01)

        for plat_name, plat in data.get("platforms", {}).items():
            with self.subTest(platform=plat_name):
                self.assertIn("STRATA_KV_FP8", plat.get("unset_env_guardrails", []))

        for preset in data.get("presets", []):
            pid = preset.get("preset_id", "<unknown>")
            env = preset.get("env", {})
            with self.subTest(preset=pid):
                self.assertLessEqual(float(preset.get("delta_kld", 1.0)), 0.01)
                self.assertNotEqual(str(env.get("STRATA_HC_Q8", "0")), "1")
                self.assertNotEqual(str(env.get("STRATA_KV_FP8", "0")), "1")

    def test_evaluators_enforce_0_01_kld_and_precision_locks(self) -> None:
        self.assertEqual(ab_eval.MAX_DELTA_KLD, 0.01)
        self.assertEqual(ledger.MAX_DELTA_KLD, 0.01)

        bad_kld = {
            "arm": "arm1_kld_fail",
            "reference": {"mode": "exact", "all_off": True},
            "env": {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0"},
            "delta_kld": 0.0101,
            "vmstat": {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0},
        }
        self.assertEqual(ab_eval.evaluate_record(bad_kld)["verdict"], "REJECT")

        bad_hc = {
            "arm": "arm1_hc_fail",
            "reference": {"mode": "exact", "all_off": True},
            "env": {"STRATA_HC_Q8": "1", "STRATA_KV_FP8": "0"},
            "delta_kld": 0.001,
            "vmstat": {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0},
        }
        self.assertEqual(ab_eval.evaluate_record(bad_hc)["verdict"], "REJECT")

        bad_kv = {
            "arm": "arm1_kv_fail",
            "reference": {"mode": "exact", "all_off": True},
            "env": {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "1"},
            "delta_kld": 0.001,
            "vmstat": {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0},
        }
        self.assertEqual(ab_eval.evaluate_record(bad_kv)["verdict"], "REJECT")

        passed, failures, _ = phase_c.evaluate_phase_c_run(
            {
                "stage": "default",
                "delta_kld": 0.015,
                "env": {"STRATA_HC_Q8": "1", "STRATA_KV_FP8": "1"},
            }
        )
        self.assertFalse(passed)
        self.assertTrue(any("STRATA_HC_Q8" in f for f in failures))
        self.assertTrue(any("STRATA_KV_FP8" in f for f in failures))
        self.assertTrue(any("delta_kld" in f for f in failures))


class TestNoUnprefixedToolsShInvocations(unittest.TestCase):
    """Invariant 6: No unprefixed 100644 tools/*.sh invocations in docs/tests/workflows."""

    _BASH_PREFIX_RE = re.compile(
        r"(?:^|[\s\"'`(;])(?:sudo\s+)?(?:ba)?sh(?:\s+-[a-zA-Z0-9]+)*\s+[\"']?$"
    )
    _FENCE_RE = re.compile(r"```(?:bash|sh|shell|zsh)\n(.*?)```", re.DOTALL)
    _CMD_IN_FENCE_RE = re.compile(
        r"(?:^|&&|\|\||;|\$\(|`)\s*(?:sudo\s+)?(?:\./)?(tools/(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.sh)\b"
    )

    def _find_unprefixed_in_markdown_dir(self, base_dir: Path) -> list[str]:
        modes = _git_file_modes()
        violations: list[str] = []
        for path in sorted(base_dir.rglob("*.md")):
            if "bench-results" in path.parts or "history" in path.parts:
                continue
            txt = path.read_text(encoding="utf-8", errors="replace")
            for block_m in self._FENCE_RE.finditer(txt):
                block = block_m.group(1)
                block_start_line = txt[: block_m.start()].count("\n") + 1
                for offset, raw_line in enumerate(block.splitlines(), 1):
                    line = raw_line.strip()
                    if not line or line.startswith("#"):
                        continue
                    for m in self._CMD_IN_FENCE_RE.finditer(line):
                        before = line[: m.start()]
                        if self._BASH_PREFIX_RE.search(before):
                            continue
                        script_rel = m.group(1)
                        if modes.get(script_rel, "100644") != "100755":
                            violations.append(
                                f"{path.relative_to(REPO_ROOT)}:{block_start_line + offset}: "
                                f"[{modes.get(script_rel, '100644')}] {line}"
                            )
        return violations

    def test_agy_docs_have_no_unprefixed_100644_tools_sh(self) -> None:
        violations = self._find_unprefixed_in_markdown_dir(AGY_DOCS_DIR)
        self.assertEqual(violations, [], f"Unprefixed 100644 tools/*.sh in docs/agy/: {violations}")


    def test_tests_have_no_unprefixed_100644_tools_sh_subprocesses(self) -> None:
        modes = _git_file_modes()
        subproc_re = re.compile(r'\[\s*["\'](?:\./)?(tools/(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.sh)["\']')
        violations: list[str] = []
        for path in sorted(TESTS_DIR.rglob("*.py")):
            txt = path.read_text(encoding="utf-8", errors="replace")
            for ln, line in enumerate(txt.splitlines(), 1):
                for m in subproc_re.finditer(line):
                    script_rel = m.group(1)
                    if modes.get(script_rel, "100644") != "100755":
                        violations.append(f"{path.relative_to(REPO_ROOT)}:{ln}: {line.strip()}")
        self.assertEqual(violations, [], f"Unprefixed 100644 tools/*.sh subprocess in tests/: {violations}")

    def test_workflows_have_no_unprefixed_100644_tools_sh(self) -> None:
        modes = _git_file_modes()
        sh_re = re.compile(r"(?<![/\w.-])(?:\./)?(tools/(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.sh)\b")
        violations: list[str] = []
        for base in (WORKFLOWS_DIR, TOOLS_CI_DIR):
            if not base.exists():
                continue
            for path in sorted(base.rglob("*.y*ml")):
                txt = path.read_text(encoding="utf-8", errors="replace")
                for ln, line in enumerate(txt.splitlines(), 1):
                    stripped = line.strip()
                    if not stripped or stripped.startswith("#") or stripped.startswith("- name:"):
                        continue
                    # Skip YAML path-filter list entries (e.g., `paths: - tools/...`)
                    if stripped.startswith("- ") and "run:" not in stripped:
                        continue
                    for m in sh_re.finditer(line):
                        before = line[: m.start()]
                        if self._BASH_PREFIX_RE.search(before):
                            continue
                        script_rel = m.group(1)
                        if modes.get(script_rel, "100644") != "100755":
                            violations.append(f"{path.relative_to(REPO_ROOT)}:{ln}: {stripped}")
        self.assertEqual(violations, [], f"Unprefixed 100644 tools/*.sh in workflows: {violations}")


if __name__ == "__main__":
    unittest.main()
