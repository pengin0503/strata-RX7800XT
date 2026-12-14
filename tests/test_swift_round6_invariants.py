"""Round-6 Swift Q4Lite Hardware Autotuner & Invariant Suite (hardware-free, CPU-only).

Verifies across all 4 RX 7800 XT autotuner tools:
  - tools/gfx1101_shape_lut_autotuner.py
  - tools/strata_rx7800xt_common_autotune.py
  - tools/strata_zero_config_autotuner.py
  - tools/strata_tune.py

Coverage:
  1. Swift Q4Lite Round-5 + Round-6 candidate generation (15360 MiB display & 15872 MiB headless).
  2. Hard gate enforcement: KLD <= 0.006 (NaN/Inf/negative/over-threshold rejection),
     Needle 3/3, <= 52 MiB MALL cap, 0-SSD (SwapUsed == 0, STRATA_DRIVE_TEMP unset),
     STRATA_HC_Q8=0, STRATA_KV_FP8=0, 15360 MiB cap enforcement, finite metrics only.
  3. Zero "=0" pollution of presence-only flags & zero module-level cached getenv.
  4. Safe dry-run planning mode & byte-for-byte deterministic JSON export.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import gfx1101_shape_lut_autotuner as lut_tuner  # noqa: E402
import strata_rx7800xt_common_autotune as common_tuner  # noqa: E402
import strata_tune as stune  # noqa: E402
import strata_zero_config_autotuner as zero_tuner  # noqa: E402

ENGINE_DIR = REPO_ROOT / "engine"

ROUND6_SWITCH_KEYS = (
    "STRATA_HIP_GRAPH_SHAPE_CACHE",
    "STRATA_LM_HEAD_NT_STREAM",
    "STRATA_SWIFT_DYN_SPEC_DEPTH",
    "STRATA_SWIFT_TREE_SPEC",
    "STRATA_CPU_POOL_SPIN_US",
    "STRATA_LEARNED_EXPERT_PLACEMENT",
    "STRATA_PLE_PREDICTIVE_PREFETCH",
    "STRATA_KV_DYNAMIC_DEMOTION",
    "STRATA_KV_ROTATED_Q4",
)

# Round-6 drifted/hallucinated names that MUST NEVER reappear in any autotuner or test.
DRIFTED_ROUND6_ENV_NAMES = (
    "STRATA_SWIFT_HIP_GRAPH_SHAPE_CACHE",
    "STRATA_SWIFT_LM_HEAD_NT_STREAM",
    "STRATA_SWIFT_DYNAMIC_SPEC_DEPTH",
    "STRATA_SWIFT_SPEC_DEPTH_MAX",
    "STRATA_SWIFT_TREE_SPEC_WIDTH",
    "STRATA_SWIFT_RYZEN9700X_POOL_SPIN",
    "STRATA_CPU_SPIN_US",
    "STRATA_SWIFT_LEARNED_EXPERT_PLACEMENT",
    "STRATA_SWIFT_PLE_PREDICTIVE_PREFETCH",
    "STRATA_SWIFT_PLE_PREFETCH_DEPTH",
    "STRATA_SWIFT_DYNAMIC_KV_DEMOTION",
    "STRATA_SWIFT_KV_ROTATED_Q4",
)


def _engine_strata_env_names() -> set[str]:
    names: set[str] = set()
    pat = re.compile(r'"(STRATA_[A-Z0-9_]+)"')
    src_dir = ENGINE_DIR / "src"
    if src_dir.is_dir():
        for root in (ENGINE_DIR / "include", src_dir):
            if not root.is_dir():
                continue
            for path in root.rglob("*"):
                if path.is_file() and path.suffix in {".hpp", ".h", ".cuh", ".inl", ".cpp", ".cu", ".c"}:
                    names.update(pat.findall(path.read_text(encoding="utf-8", errors="replace")))
        return names
    proc = subprocess.run(
        ["git", "grep", "-hoE", '"STRATA_[A-Z0-9_]+"', "HEAD", "--", "engine/include", "engine/src"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    for line in proc.stdout.splitlines():
        token = line.strip().strip('"')
        if token.startswith("STRATA_"):
            names.add(token)
    return names

PRESENCE_ONLY_KEYS = (
    "STRATA_RDNA_KQ_ALL",
    "STRATA_KV_MAIN_OFF",
    "STRATA_MOE_DECOUPLED_K1",
    "STRATA_MOE_DECOUPLED_K2",
)


def _valid_env(cap_mib: int = 15360, mall_mib: int = 52) -> dict[str, str]:
    return {
        "HIP_VISIBLE_DEVICES": "0",
        "STRATA_HIP_SAFE_CAP_MIB": str(cap_mib),
        "STRATA_HC_Q8": "0",
        "STRATA_KV_FP8": "0",
        "STRATA_HIP_GRAPH": "1",
        "STRATA_L2_PF": "2",
        "STRATA_L2_PF_MIB": str(mall_mib),
        "STRATA_SWIFT_MALL_COLD": "1",
        "STRATA_HIP_GRAPH_SHAPE_CACHE": "1",
        "STRATA_LM_HEAD_NT_STREAM": "1",
        "STRATA_SWIFT_DYN_SPEC_DEPTH": "1",
        "STRATA_SWIFT_TREE_SPEC": "0",
        "STRATA_CPU_POOL_SPIN_US": "50",
        "STRATA_LEARNED_EXPERT_PLACEMENT": "1",
        "STRATA_PLE_PREDICTIVE_PREFETCH": "1",
        "STRATA_KV_DYNAMIC_DEMOTION": "1",
        "STRATA_KV_ROTATED_Q4": "0",
    }


def _valid_metrics(vram_mib: float = 15200.0, mall_mib: float = 52.0) -> dict[str, object]:
    return {
        "kld": 0.0042,
        "kld_mean": 0.0042,
        "needle_passed": 3,
        "needle_total": 3,
        "swap_used_kib": 0,
        "swap_used_gib": 0.0,
        "mall_mib": mall_mib,
        "vram_mib": vram_mib,
        "tok_s": 155.4,
    }


class TestSwiftRound6Invariants(unittest.TestCase):
    def test_candidate_generation_covers_round5_and_round6_switches_without_pollution(self) -> None:
        for cap_mib in (15360, 15872):
            with self.subTest(cap_mib=cap_mib):
                os_lut = "ubuntu_2404_display" if cap_mib == 15360 else "ubuntu_2404_headless"
                os_zero = "linux-display" if cap_mib == 15360 else "linux-headless"

                common_cands = common_tuner.build_swift_q4lite_round6_candidates(
                    cap_mib=cap_mib, mall_mib=52, include_presence_only=True
                )
                tune_cands = stune.generate_swift_round6_candidates(
                    cap_mib=cap_mib, mall_mib=52, include_presence_only=True
                )
                lut_profile = lut_tuner.generate_swift_q4lite_search_profile(
                    os_profile_name=os_lut, mall_mib=52, dry_run=True
                )
                zero_plan = zero_tuner.recommend_swift_q4lite_plan(
                    prompt="Implement a HIP kernel in C++",
                    prompt_tokens=1024,
                    conversation_tokens=65536,
                    acceptance_rate=0.80,
                    os_profile=os_zero,
                    mall_mib=52,
                    dry_run=True,
                )

                self.assertGreaterEqual(len(common_cands), 4)
                self.assertGreaterEqual(len(tune_cands), 3)
                self.assertGreaterEqual(len(lut_profile["env_candidates"]), 3)
                self.assertEqual(lut_profile["vram_cap_mib"], cap_mib)
                self.assertEqual(zero_plan["vram_cap_mib"], cap_mib)

                all_envs = (
                    [c["env"] for c in common_cands]
                    + [c["env"] for c in tune_cands]
                    + [c["env"] for c in lut_profile["env_candidates"]]
                    + [zero_plan["env"]]
                )
                for env in all_envs:
                    self.assertEqual(env["STRATA_HIP_SAFE_CAP_MIB"], str(cap_mib))
                    self.assertEqual(env["STRATA_HC_Q8"], "0")
                    self.assertEqual(env["STRATA_KV_FP8"], "0")
                    self.assertNotIn("STRATA_DRIVE_TEMP", env)
                    self.assertNotIn("GPU_MAX_HW_QUEUES", env)
                    self.assertNotIn("HSA_OVERRIDE_GFX_VERSION", env)
                    self.assertLessEqual(int(env["STRATA_L2_PF_MIB"]), 52)
                    for po in PRESENCE_ONLY_KEYS:
                        if po in env:
                            self.assertEqual(env[po], "1", f"presence-only flag {po} polluted with {env[po]!r}")

                # Verify every Round-6 switch appears across generated candidate sets
                combined_keys = set().union(*(e.keys() for e in all_envs))
                for sw in ROUND6_SWITCH_KEYS:
                    self.assertIn(sw, combined_keys, f"missing Round-6 switch {sw}")

    def test_kld_nan_inf_negative_and_over_threshold_rejected(self) -> None:
        env = _valid_env(15360, 52)
        # Boundary pass at exact 0.006
        ok_metrics = _valid_metrics()
        ok_metrics["kld"] = 0.006
        ok_metrics["kld_mean"] = 0.006
        self.assertEqual(common_tuner.validate_swift_round6_gate(env, ok_metrics, cap_mib=15360), [])
        self.assertEqual(lut_tuner.evaluate_swift_round6_gates(env, ok_metrics, vram_cap_mib=15360)[0], True)
        self.assertEqual(zero_tuner.validate_swift_q4lite_gates(env, ok_metrics, os_profile="linux-display"), [])
        self.assertEqual(stune.validate_swift_round6_metrics(ok_metrics, cap_mib=15360), [])

        for bad_kld in (float("nan"), float("inf"), float("-inf"), -0.0001, 0.006001, 0.02):
            with self.subTest(bad_kld=bad_kld):
                bad = _valid_metrics()
                bad["kld"] = bad_kld
                bad["kld_mean"] = bad_kld
                self.assertTrue(common_tuner.validate_swift_round6_gate(env, bad, cap_mib=15360))
                self.assertFalse(lut_tuner.evaluate_swift_round6_gates(env, bad, vram_cap_mib=15360)[0])
                self.assertTrue(zero_tuner.validate_swift_q4lite_gates(env, bad, os_profile="linux-display"))
                self.assertTrue(stune.validate_swift_round6_metrics(bad, cap_mib=15360))

    def test_needle_3_of_3_and_finite_metrics_enforced(self) -> None:
        env = _valid_env(15360, 52)
        for bad_needle in ((2, 3), (0, 3), (3, 4), (None, 3), (3, None)):
            with self.subTest(bad_needle=bad_needle):
                m = _valid_metrics()
                m["needle_passed"], m["needle_total"] = bad_needle
                self.assertTrue(common_tuner.validate_swift_round6_gate(env, m, cap_mib=15360))
                self.assertFalse(lut_tuner.evaluate_swift_round6_gates(env, m, vram_cap_mib=15360)[0])
                self.assertTrue(zero_tuner.validate_swift_q4lite_gates(env, m, os_profile="linux-display"))
                self.assertTrue(stune.validate_swift_round6_metrics(m, cap_mib=15360))

        # Non-finite auxiliary metric rejected
        for bad_val in (float("nan"), float("inf")):
            m = _valid_metrics()
            m["tok_s"] = bad_val
            self.assertTrue(common_tuner.validate_swift_round6_gate(env, m, cap_mib=15360))
            self.assertFalse(lut_tuner.evaluate_swift_round6_gates(env, m, vram_cap_mib=15360)[0])
            self.assertTrue(zero_tuner.validate_swift_q4lite_gates(env, m, os_profile="linux-display"))
            self.assertTrue(stune.validate_swift_round6_metrics(m, cap_mib=15360))

    def test_mall_over_52_mib_rejected(self) -> None:
        # Candidate generators reject mall_mib > 52
        with self.assertRaises(common_tuner.InvariantViolationError):
            common_tuner.build_swift_q4lite_round6_candidates(cap_mib=15360, mall_mib=53)
        with self.assertRaises(ValueError):
            lut_tuner.generate_swift_q4lite_search_profile("ubuntu_2404_display", mall_mib=53)
        with self.assertRaises(ValueError):
            zero_tuner.build_swift_q4lite_env("linux-display", mall_mib=53)
        with self.assertRaises(stune.GuardrailViolationError):
            stune.generate_swift_round6_candidates(cap_mib=15360, mall_mib=53)

        # Gate validators reject > 52 MiB in either env or metrics
        bad_env = _valid_env(15360, mall_mib=53)
        ok_metrics = _valid_metrics(mall_mib=48.0)
        self.assertTrue(common_tuner.validate_swift_round6_gate(bad_env, ok_metrics, cap_mib=15360))
        self.assertFalse(lut_tuner.evaluate_swift_round6_gates(bad_env, ok_metrics, vram_cap_mib=15360)[0])
        self.assertTrue(zero_tuner.validate_swift_q4lite_gates(bad_env, ok_metrics, os_profile="linux-display"))
        self.assertTrue(stune.validate_swift_round6_flags(bad_env, cap_mib=15360))

        ok_env = _valid_env(15360, mall_mib=52)
        bad_metrics = _valid_metrics(mall_mib=52.5)
        self.assertTrue(common_tuner.validate_swift_round6_gate(ok_env, bad_metrics, cap_mib=15360))
        self.assertFalse(lut_tuner.evaluate_swift_round6_gates(ok_env, bad_metrics, vram_cap_mib=15360)[0])
        self.assertTrue(zero_tuner.validate_swift_q4lite_gates(ok_env, bad_metrics, os_profile="linux-display"))
        self.assertTrue(stune.validate_swift_round6_metrics(bad_metrics, cap_mib=15360))

    def test_kv_fp8_hc_q8_drive_temp_swap_and_presence_only_rejected(self) -> None:
        ok_metrics = _valid_metrics()

        # STRATA_KV_FP8=1, STRATA_HC_Q8=1, STRATA_DRIVE_TEMP set, presence-only =0
        bad_env_cases = [
            ("kv_fp8", {**_valid_env(), "STRATA_KV_FP8": "1"}),
            ("hc_q8", {**_valid_env(), "STRATA_HC_Q8": "1"}),
            ("drive_temp", {**_valid_env(), "STRATA_DRIVE_TEMP": "/tmp/nvme_spill"}),
            ("presence_zero_kq", {**_valid_env(), "STRATA_RDNA_KQ_ALL": "0"}),
            ("presence_zero_kv", {**_valid_env(), "STRATA_KV_MAIN_OFF": "0"}),
            ("presence_zero_k1", {**_valid_env(), "STRATA_MOE_DECOUPLED_K1": "0"}),
            ("presence_zero_k2", {**_valid_env(), "STRATA_MOE_DECOUPLED_K2": "0"}),
        ]
        for label, bad_env in bad_env_cases:
            with self.subTest(case=label):
                self.assertTrue(common_tuner.validate_swift_round6_gate(bad_env, ok_metrics, cap_mib=15360))
                self.assertFalse(lut_tuner.evaluate_swift_round6_gates(bad_env, ok_metrics, vram_cap_mib=15360)[0])
                self.assertTrue(zero_tuner.validate_swift_q4lite_gates(bad_env, ok_metrics, os_profile="linux-display"))
                self.assertTrue(stune.validate_swift_round6_flags(bad_env, cap_mib=15360))

        # SwapUsed > 0 rejected
        swap_metrics = _valid_metrics()
        swap_metrics["swap_used_kib"] = 4
        swap_metrics["swap_used_gib"] = 0.001
        ok_env = _valid_env()
        self.assertTrue(common_tuner.validate_swift_round6_gate(ok_env, swap_metrics, cap_mib=15360))
        self.assertFalse(lut_tuner.evaluate_swift_round6_gates(ok_env, swap_metrics, vram_cap_mib=15360)[0])
        self.assertTrue(zero_tuner.validate_swift_q4lite_gates(ok_env, swap_metrics, os_profile="linux-display"))
        self.assertTrue(stune.validate_swift_round6_metrics(swap_metrics, cap_mib=15360))

    def test_15360_display_cap_enforcement(self) -> None:
        # Exceeding 15360 MiB display cap is rejected across all 4 tools
        env_display = _valid_env(cap_mib=15360)
        over_cap_metrics = _valid_metrics(vram_mib=15361.0)
        self.assertTrue(common_tuner.validate_swift_round6_gate(env_display, over_cap_metrics, cap_mib=15360))
        self.assertFalse(lut_tuner.evaluate_swift_round6_gates(env_display, over_cap_metrics, vram_cap_mib=15360)[0])
        self.assertTrue(zero_tuner.validate_swift_q4lite_gates(env_display, over_cap_metrics, os_profile="linux-display"))
        self.assertTrue(stune.validate_swift_round6_metrics(over_cap_metrics, cap_mib=15360))

        # Setting STRATA_HIP_SAFE_CAP_MIB=15872 while targeting 15360 display cap is rejected
        env_headless = _valid_env(cap_mib=15872)
        ok_metrics = _valid_metrics(vram_mib=15200.0)
        self.assertTrue(common_tuner.validate_swift_round6_gate(env_headless, ok_metrics, cap_mib=15360))
        self.assertFalse(lut_tuner.evaluate_swift_round6_gates(env_headless, ok_metrics, vram_cap_mib=15360)[0])
        self.assertTrue(zero_tuner.validate_swift_q4lite_gates(env_headless, ok_metrics, os_profile="linux-display"))
        self.assertTrue(stune.validate_swift_round6_flags(env_headless, cap_mib=15360))

        # Arbitrary / unsupported caps rejected
        for bad_cap in (0, -1, 14848, 15359, 15873, 16384):
            with self.subTest(bad_cap=bad_cap):
                with self.assertRaises(common_tuner.InvariantViolationError):
                    common_tuner.build_swift_q4lite_round6_candidates(cap_mib=bad_cap)
                with self.assertRaises(stune.GuardrailViolationError):
                    stune.generate_swift_round6_candidates(cap_mib=bad_cap)

    def test_dry_run_json_determinism_api_and_cli(self) -> None:
        # API-level determinism
        p1 = json.dumps(common_tuner.swift_q4lite_dry_run_plan(15360), sort_keys=True, allow_nan=False)
        p2 = json.dumps(common_tuner.swift_q4lite_dry_run_plan(15360), sort_keys=True, allow_nan=False)
        self.assertEqual(p1, p2)

        l1 = json.dumps(lut_tuner.generate_swift_q4lite_search_profile("ubuntu_2404_display", dry_run=True), sort_keys=True, allow_nan=False)
        l2 = json.dumps(lut_tuner.generate_swift_q4lite_search_profile("ubuntu_2404_display", dry_run=True), sort_keys=True, allow_nan=False)
        self.assertEqual(l1, l2)

        z1 = json.dumps(zero_tuner.recommend_swift_q4lite_plan(os_profile="linux-display", dry_run=True), sort_keys=True, allow_nan=False)
        z2 = json.dumps(zero_tuner.recommend_swift_q4lite_plan(os_profile="linux-display", dry_run=True), sort_keys=True, allow_nan=False)
        self.assertEqual(z1, z2)

        t1 = json.dumps(stune.build_swift_round6_dry_run_plan(cap_mib=15360), sort_keys=True, allow_nan=False)
        t2 = json.dumps(stune.build_swift_round6_dry_run_plan(cap_mib=15360), sort_keys=True, allow_nan=False)
        self.assertEqual(t1, t2)

        # CLI-level determinism across all 4 tools
        cli_cmds = [
            [sys.executable, str(TOOLS_DIR / "strata_rx7800xt_common_autotune.py"), "--swift-round6-plan", "--dry-run", "--cap-mib", "15360"],
            [sys.executable, str(TOOLS_DIR / "gfx1101_shape_lut_autotuner.py"), "swift-search", "--os", "ubuntu_2404_display", "--dry-run"],
            [sys.executable, str(TOOLS_DIR / "strata_zero_config_autotuner.py"), "--swift-q4lite", "--os-profile", "linux-display", "--dry-run", "--format", "json"],
            [sys.executable, str(TOOLS_DIR / "strata_tune.py"), "swift-plan", "--cap-mib", "15360", "--dry-run"],
        ]
        for cmd in cli_cmds:
            with self.subTest(cmd=Path(cmd[1]).name):
                r1 = subprocess.run(cmd, capture_output=True, text=True, check=True)
                r2 = subprocess.run(cmd, capture_output=True, text=True, check=True)
                self.assertEqual(r1.stdout, r2.stdout)
                parsed = json.loads(r1.stdout)
                self.assertTrue(parsed.get("dry_run"))

    def test_no_module_level_cached_getenv_in_autotuner_tools(self) -> None:
        owned_tools = (
            TOOLS_DIR / "gfx1101_shape_lut_autotuner.py",
            TOOLS_DIR / "strata_rx7800xt_common_autotune.py",
            TOOLS_DIR / "strata_zero_config_autotuner.py",
            TOOLS_DIR / "strata_tune.py",
        )
        pat = re.compile(r"^[A-Z0-9_]+\s*=\s*os\.(?:getenv\(|environ\.get\(|environ\[)", re.MULTILINE)
        for path in owned_tools:
            text = path.read_text(encoding="utf-8")
            self.assertNotRegex(text, pat, f"module-level cached getenv found in {path.name}")



    def test_no_env_name_drift_against_cpp_engine(self) -> None:
        engine_envs = _engine_strata_env_names()
        self.assertGreater(len(engine_envs), 20, "expected C++ engine STRATA_* env names")

        # 1. None of the 12 previously drifted Round-6 env names may appear in any autotuner source.
        owned_tools = (
            TOOLS_DIR / "gfx1101_shape_lut_autotuner.py",
            TOOLS_DIR / "strata_rx7800xt_common_autotune.py",
            TOOLS_DIR / "strata_zero_config_autotuner.py",
            TOOLS_DIR / "strata_tune.py",
        )
        for path in owned_tools:
            text = path.read_text(encoding="utf-8")
            for drifted in DRIFTED_ROUND6_ENV_NAMES:
                self.assertNotIn(drifted, text, f"drifted env name {drifted} found in {path.name}")

        # 2. Every STRATA_* env var emitted by all 4 Swift Q4Lite candidate/plan builders MUST exist in C++.
        all_envs = (
            [c["env"] for c in common_tuner.build_swift_q4lite_round6_candidates(15360, include_presence_only=True)]
            + [c["env"] for c in stune.generate_swift_round6_candidates(cap_mib=15360, include_presence_only=True)]
            + [c["env"] for c in lut_tuner.generate_swift_q4lite_search_profile("ubuntu_2404_display", dry_run=True)["env_candidates"]]
            + [zero_tuner.recommend_swift_q4lite_plan(os_profile="linux-display", conversation_tokens=65536, acceptance_rate=0.80, dry_run=True)["env"]]
        )
        emitted_strata = {k for env in all_envs for k in env if k.startswith("STRATA_")}
        missing = sorted(emitted_strata - engine_envs)
        self.assertEqual(missing, [], f"autotuners emit STRATA_* env vars absent from C++ engine: {missing}")

    def test_round7_edge_case_gates_and_invalid_profiles(self) -> None:
        ok_env = _valid_env(15360, 52)
        ok_metrics = _valid_metrics()

        # 1. Empty-string forbidden env vars (e.g. STRATA_DRIVE_TEMP="") are non-null in getenv() and must be rejected.
        for forbidden in ("STRATA_DRIVE_TEMP", "GPU_MAX_HW_QUEUES", "HSA_OVERRIDE_GFX_VERSION"):
            with self.subTest(forbidden_empty=forbidden):
                bad_env = {**ok_env, forbidden: ""}
                self.assertTrue(common_tuner.validate_swift_round6_gate(bad_env, ok_metrics, cap_mib=15360))
                self.assertFalse(lut_tuner.evaluate_swift_round6_gates(bad_env, ok_metrics, vram_cap_mib=15360)[0])
                self.assertTrue(zero_tuner.validate_swift_q4lite_gates(bad_env, ok_metrics, os_profile="linux-display"))
                self.assertTrue(stune.validate_swift_round6_flags(bad_env, cap_mib=15360))

        # 2. swap_used_gib > 0 alone (even when swap_used_kib == 0) must be rejected everywhere.
        swap_gib_only = {**ok_metrics, "swap_used_kib": 0, "swap_used_gib": 0.25}
        self.assertTrue(common_tuner.validate_swift_round6_gate(ok_env, swap_gib_only, cap_mib=15360))
        self.assertFalse(lut_tuner.evaluate_swift_round6_gates(ok_env, swap_gib_only, vram_cap_mib=15360)[0])
        self.assertTrue(zero_tuner.validate_swift_q4lite_gates(ok_env, swap_gib_only, os_profile="linux-display"))
        self.assertTrue(stune.validate_swift_round6_metrics(swap_gib_only, cap_mib=15360))

        # 3. Mismatched kld vs kld_mean (one valid, one over-limit or NaN) must be rejected everywhere.
        for bad_pair in ({"kld": 0.001, "kld_mean": 0.02}, {"kld": 0.02, "kld_mean": 0.001}, {"kld": 0.001, "kld_mean": float("nan")}):
            with self.subTest(bad_pair=bad_pair):
                m = {**ok_metrics, **bad_pair}
                self.assertTrue(common_tuner.validate_swift_round6_gate(ok_env, m, cap_mib=15360))
                self.assertFalse(lut_tuner.evaluate_swift_round6_gates(ok_env, m, vram_cap_mib=15360)[0])
                self.assertTrue(zero_tuner.validate_swift_q4lite_gates(ok_env, m, os_profile="linux-display"))
                self.assertTrue(stune.validate_swift_round6_metrics(m, cap_mib=15360))

        # 4. Negative metrics, non-positive throughput, and bool KLD must be rejected everywhere.
        for bad_metric in (
            {"tok_s": -10.0},
            {"tok_s": 0.0},
            {"ram_mib": -1.0},
            {"kld": False, "kld_mean": False},
        ):
            with self.subTest(bad_metric=bad_metric):
                m = {**ok_metrics, **bad_metric}
                self.assertTrue(common_tuner.validate_swift_round6_gate(ok_env, m, cap_mib=15360))
                self.assertFalse(lut_tuner.evaluate_swift_round6_gates(ok_env, m, vram_cap_mib=15360)[0])
                self.assertTrue(zero_tuner.validate_swift_q4lite_gates(ok_env, m, os_profile="linux-display"))
                self.assertTrue(stune.validate_swift_round6_metrics(m, cap_mib=15360))

        # 5. Invalid autotuner profiles (bool caps/mall, negative mall, unsupported OS) must raise.
        with self.assertRaises(common_tuner.InvariantViolationError):
            common_tuner.build_swift_q4lite_round6_candidates(cap_mib=True)  # type: ignore[arg-type]
        with self.assertRaises(common_tuner.InvariantViolationError):
            common_tuner.build_swift_q4lite_round6_candidates(cap_mib=15360, mall_mib=-1)
        with self.assertRaises(ValueError):
            lut_tuner.generate_swift_q4lite_search_profile("windows_11_wddm")
        with self.assertRaises(ValueError):
            zero_tuner.recommend_swift_q4lite_plan(os_profile="win11-wddm")
        with self.assertRaises(stune.GuardrailViolationError):
            stune.generate_swift_round6_candidates(cap_mib=15360, mall_mib=True)  # type: ignore[arg-type]

        # 6. strata_tune.validate_rx7800xt_invariants must reject negative memory/KLD/pagefile metrics.
        for bad_rx in ({"vram_mib": -10.0}, {"ram_mib": -1.0}, {"kld_mean": -0.001}, {"pagefile_bytes": -1}):
            with self.subTest(bad_rx=bad_rx):
                self.assertTrue(stune.validate_rx7800xt_invariants(bad_rx))


if __name__ == "__main__":
    unittest.main()
