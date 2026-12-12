"""Hardware-free unit tests for terminal/serve/mix_serve_adapter.py."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVE_DIR = REPO_ROOT / "terminal" / "serve"
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

from mix_serve_adapter import (  # noqa: E402
    LORA_ALPHA_STACK_PRESETS,
    Q8_0_BYTES_RATIO,
    TASK_LORA_ROUTE_PROFILES,
    VETTED_LORA_ADAPTERS,
    LoraAdapterSpec,
    MixVramBudget,
    MockMixServeSession,
    build_auto_tune_super_lora_cli_command,
    build_mix_serve_plan,
    build_super_lora_cli_command,
    build_verify_super_lora_cli_command,
    classify_prompt_task_intent,
    compute_lora_synergy_metrics,
    compute_mix_vram_budget,
    compute_routed_lora_scales,
    compute_safe_prefill_chunk,
    detect_double_uncensoring_conflict,
    estimate_lora_vram_mib,
    format_lora_env_specs,
    normalize_lora_specs,
    parse_mix_serve_line,
    select_kv_format,
)


class MixServeAdapterTests(unittest.TestCase):
    def test_fp8_kv_is_strictly_rejected(self) -> None:
        with self.assertRaises(ValueError):
            select_kv_format(32768, "fp8")

    def test_auto_kv_selection_by_context_length(self) -> None:
        self.assertEqual(select_kv_format(16384, "auto"), "fp16")
        self.assertEqual(select_kv_format(32768, "auto"), "fp16")
        self.assertEqual(select_kv_format(98304, "auto"), "int8")
        self.assertEqual(select_kv_format(196608, "auto"), "k8v4")
        self.assertEqual(select_kv_format(262144, "auto"), "k8v4")

    def test_192k_display_and_256k_headless_step_down_prefill_chunk_for_512mib_margin(self) -> None:
        display_192k = compute_safe_prefill_chunk(
            n_ctx=196608,
            kv_format="k8v4",
            os_profile="linux-display",
            requested_chunk=2048,
        )
        self.assertLess(display_192k.prefill_chunk, 2048)
        self.assertTrue(display_192k.fits_with_margin)
        self.assertLessEqual(display_192k.estimated_peak_mib, 15360.0 - 512.0)

        display_256k = compute_safe_prefill_chunk(
            n_ctx=262144,
            kv_format="k8v4",
            os_profile="linux-display",
            requested_chunk=2048,
        )
        self.assertEqual(display_256k.prefill_chunk, 256)
        self.assertFalse(display_256k.fits_with_margin)

        headless_256k = compute_safe_prefill_chunk(
            n_ctx=262144,
            kv_format="k8v4",
            os_profile="linux-headless",
            requested_chunk=2048,
        )
        self.assertEqual(headless_256k.prefill_chunk, 256)
        self.assertTrue(headless_256k.fits_with_margin)
        self.assertLessEqual(headless_256k.estimated_peak_mib, 15872.0 - 512.0)

    def test_schema_os_profile_aliases_resolve_correctly(self) -> None:
        budget_disp = compute_safe_prefill_chunk(
            n_ctx=98304,
            kv_format="int8",
            os_profile="ubuntu_2404_display",
        )
        self.assertEqual(budget_disp.os_profile, "linux-display")
        self.assertEqual(budget_disp.safe_cap_mib, 15360)

        budget_hl = compute_safe_prefill_chunk(
            n_ctx=262144,
            kv_format="k8v4",
            os_profile="ubuntu_2404_headless",
        )
        self.assertEqual(budget_hl.os_profile, "linux-headless")
        self.assertEqual(budget_hl.safe_cap_mib, 15872)
        self.assertTrue(budget_hl.fits_with_margin)

    def test_unknown_os_profile_falls_back_to_win11_wddm_cap(self) -> None:
        budget = compute_safe_prefill_chunk(
            n_ctx=32768,
            kv_format="fp16",
            os_profile="unknown-os",
        )
        self.assertEqual(budget.os_profile, "win11-wddm")
        self.assertEqual(budget.safe_cap_mib, 14848)

    def test_build_plan_enforces_invariants_and_mtp_rejection_sampling(self) -> None:
        plan = build_mix_serve_plan(
            binary_path="/opt/strata/strata-mix",
            model_path="/mnt/k-drive/mix-s.mix",
            ple_path="/mnt/k-drive/ple.gguf",
            n_ctx=98304,
            kv_format="auto",
            os_profile="linux-display",
            frspec_profile="48k-ja",
            temperature=0.6,
            base_env={"STRATA_DRIVE_TEMP": "/tmp/forbidden", "PATH": "/usr/bin"},
        )
        self.assertNotIn("STRATA_DRIVE_TEMP", plan.env)
        self.assertIn("STRATA_DRIVE_TEMP", plan.unset_env)
        self.assertEqual(plan.env["STRATA_HC_Q8"], "0")
        self.assertEqual(plan.env["STRATA_KV_FP8"], "0")
        self.assertEqual(plan.env["STRATA_HIP_SAFE_CAP_MIB"], "15360")
        self.assertEqual(plan.env["STRATA_MTP_FRSPEC_PROFILE"], "48k-ja")
        self.assertEqual(plan.env["STRATA_MTP_REJECTION_SAMPLING"], "1")
        self.assertIn("--serve", plan.argv)
        self.assertIn("int8", plan.argv)

    def test_mock_session_wire_protocol_and_multiturn_resume(self) -> None:
        session = MockMixServeSession(max_ctx=196608, kv_format="k8v4")
        startup = [parse_mix_serve_line(line) for line in session.startup_lines()]
        self.assertEqual(startup[0]["kind"], "INFO")
        self.assertEqual(startup[0]["fields"]["engine"], "strata-mix-serve-0")
        self.assertEqual(startup[1]["kind"], "READY")
        self.assertEqual(startup[1]["max_ctx"], 196608)
        self.assertTrue(startup[1]["supports_stop"])

        # Turn 1: fresh prompt, temperature=0.6 -> rejection-sampling MTP mode
        t1 = [parse_mix_serve_line(line) for line in session.handle_command("GEN 4 temperature=0.6 10,20,30")]
        self.assertFalse(any(ev["kind"] == "RESUME" for ev in t1))
        stat1 = [ev for ev in t1 if ev["kind"] == "STAT"][0]
        self.assertEqual(stat1["fields"]["mtp_mode"], "rejection")

        # Turn 2: strict prefix extension -> RESUME 7 (3 prompt + 4 generated)
        t2_cmd = "GEN 2 temperature=0.0 10,20,30,1001,1002,1003,1004,40,50"
        t2 = [parse_mix_serve_line(line) for line in session.handle_command(t2_cmd)]
        resume_events = [ev for ev in t2 if ev["kind"] == "RESUME"]
        self.assertEqual(len(resume_events), 1)
        self.assertEqual(resume_events[0]["reused_tokens"], 7)

        # Turn 3: diverged prompt -> safe fallback with no RESUME
        t3 = [parse_mix_serve_line(line) for line in session.handle_command("GEN 2 99,100,101")]
        self.assertFalse(any(ev["kind"] == "RESUME" for ev in t3))

        # STOP and QUIT
        stop_out = [parse_mix_serve_line(line) for line in session.handle_command("STOP")]
        self.assertEqual(stop_out[0]["kind"], "DONE")
        self.assertEqual(session.handle_command("QUIT"), [])
        self.assertTrue(session.closed)

    def test_server_parts_wiring_and_strict_resume_guard(self) -> None:
        term_dir = str(REPO_ROOT / "terminal")
        if term_dir not in sys.path:
            sys.path.insert(0, term_dir)
        from serve.server_parts.engines import (
            is_mix_serve_config,
            prepare_mix_serve_launch,
            validate_resume_prefix_extension,
        )
        from serve.server_parts.http_api import apply_rx7800xt_autotune_request_overrides

        cfg = {
            "arch": "qwen4exp_mix1",
            "model": "/home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix",
            "ple": "/home/pengin0503/models/ple.gguf",
            "n_ctx": 196608,
            "kv_format": "auto",
            "os_profile": "ubuntu_2404_display",
            "temperature": 0.6,
        }
        self.assertTrue(is_mix_serve_config(cfg, "/opt/strata/strata-mix"))
        args, env = prepare_mix_serve_launch(
            cfg,
            "/opt/strata/strata-mix",
            {"STRATA_DRIVE_TEMP": "1", "PATH": "/usr/bin"},
        )
        self.assertNotIn("--serve", args)
        self.assertIn("k8v4", args)
        self.assertNotIn("STRATA_DRIVE_TEMP", env)
        self.assertEqual(env["STRATA_HC_Q8"], "0")
        self.assertEqual(env["STRATA_KV_FP8"], "0")
        self.assertEqual(env["STRATA_HIP_SAFE_CAP_MIB"], "15360")

        # Strict prefix-extension guard for RESUME n
        self.assertEqual(validate_resume_prefix_extension([1, 2, 3], [1, 2, 3, 4], 3), 3)
        self.assertEqual(validate_resume_prefix_extension([1, 2, 3], [1, 9, 3, 4], 3), 0)
        self.assertEqual(validate_resume_prefix_extension([1, 2], [1, 2, 3], 5), 0)
        self.assertEqual(validate_resume_prefix_extension([], [1, 2], 1), 0)

        # Desktop rx7800xtAutoTune request override helper
        s1 = apply_rx7800xt_autotune_request_overrides(
            {"rx7800xtAutoTune": {"temperature": 0.55}}, {}
        )
        self.assertAlmostEqual(s1["temperature"], 0.55)
        s2 = apply_rx7800xt_autotune_request_overrides(
            {"temperature": 0.0, "rx7800xtAutoTune": {"temperature": 0.55}},
            {"temperature": 0.0},
        )
        self.assertEqual(s2["temperature"], 0.0)

    def test_multi_lora_stacking_argv_and_engines_wiring(self) -> None:
        term_dir = str(REPO_ROOT / "terminal")
        if term_dir not in sys.path:
            sys.path.insert(0, term_dir)
        from serve.server_parts.engines import prepare_mix_serve_launch

        # Normalization of mixed string / dict / disabled entries
        specs = normalize_lora_specs(
            [
                "/models/os-ja.gguf",
                {"path": "/models/omp-v3.gguf", "scale": 0.85, "enabled": True},
                {"path": "/models/disabled.gguf", "scale": 1.0, "enabled": False},
            ]
        )
        self.assertEqual(
            specs,
            (
                LoraAdapterSpec("/models/os-ja.gguf", 1.0),
                LoraAdapterSpec("/models/omp-v3.gguf", 0.85),
            ),
        )
        self.assertEqual(
            format_lora_env_specs(specs),
            "/models/os-ja.gguf@1;/models/omp-v3.gguf@0.85",
        )

        # Semicolon-delimited STRATA_MIX_LORAS string roundtrip
        from_env = normalize_lora_specs("/models/os-ja.gguf@1;/models/omp-v3.gguf@0.85")
        self.assertEqual(from_env, specs)

        # Engine launch argv emits --lora and --lora-scaled in order
        cfg = {
            "arch": "qwen4exp_mix1",
            "model": "/models/Qwen4-35B-A3B-mix-s.mix",
            "ple": "/models/ple.gguf",
            "n_ctx": 32768,
            "loras": [
                {"path": "/models/os-ja.gguf", "scale": 1.0},
                {"path": "/models/omp-v3.gguf", "scale": 0.8},
            ],
        }
        args, _env = prepare_mix_serve_launch(cfg, "/opt/strata/strata-mix", {})
        self.assertIn("--lora", args)
        self.assertIn("/models/os-ja.gguf", args)
        idx_scaled = args.index("--lora-scaled")
        self.assertEqual(args[idx_scaled + 1], "/models/omp-v3.gguf")
        self.assertEqual(args[idx_scaled + 2], "0.8")

    def test_lora_vram_budget_default_off_unchanged(self) -> None:
        self.assertEqual(estimate_lora_vram_mib(None), 0.0)
        self.assertEqual(estimate_lora_vram_mib([]), 0.0)
        self.assertEqual(
            estimate_lora_vram_mib(
                [
                    LoraAdapterSpec("/models/OS-Software-Japanese-Fix.gguf", scale=0.0),
                    {"path": "/models/omp-v3.gguf", "scale": 0.0},
                ]
            ),
            0.0,
        )

        plan_default = build_mix_serve_plan(
            binary_path="/opt/strata/strata-mix",
            model_path="/models/Qwen4-35B-A3B-mix-s.mix",
            ple_path="/models/ple.gguf",
            n_ctx=196608,
            kv_format="auto",
            os_profile="linux-display",
        )
        direct_budget = compute_mix_vram_budget(
            n_ctx=196608,
            kv_format="k8v4",
            os_profile="linux-display",
            requested_chunk=2048,
        )
        self.assertIsInstance(plan_default.budget, MixVramBudget)
        self.assertEqual(plan_default.budget.lora_vram_mib, 0.0)
        self.assertEqual(plan_default.budget, direct_budget)

    def test_stacked_os_software_and_omp_v3_vram_accounting_and_step_down(self) -> None:
        stacked_loras = [
            "/models/OS-Software-Qwen4-35B-A3B-Japanese-Fix-Heretic.gguf",
            {"path": "/models/Qwen4-35B-A3B-omp-v3-lora-f16.gguf", "scale": 0.85},
        ]
        # 240.0 (japanese-fix/heretic) + 48.0 (omp-v3) = 288.0 MiB
        self.assertEqual(estimate_lora_vram_mib(stacked_loras), 288.0)
        self.assertEqual(estimate_lora_vram_mib(["/models/custom-adapter.gguf"]), 64.0)

        # 96K on linux-display: baseline fits 1024 chunk, stacked LoRAs step down to 512 with margin intact
        base_96k = build_mix_serve_plan(
            binary_path="/opt/strata/strata-mix",
            model_path="/models/Qwen4-35B-A3B-mix-s.mix",
            ple_path="/models/ple.gguf",
            n_ctx=98304,
            kv_format="auto",
            os_profile="linux-display",
        )
        stacked_96k = build_mix_serve_plan(
            binary_path="/opt/strata/strata-mix",
            model_path="/models/Qwen4-35B-A3B-mix-s.mix",
            ple_path="/models/ple.gguf",
            n_ctx=98304,
            kv_format="auto",
            os_profile="linux-display",
            loras=stacked_loras,
        )
        self.assertEqual(stacked_96k.budget.lora_vram_mib, 288.0)
        self.assertAlmostEqual(
            stacked_96k.budget.resident_mib - base_96k.budget.resident_mib,
            288.0,
            places=2,
        )
        self.assertLess(stacked_96k.budget.prefill_chunk, base_96k.budget.prefill_chunk)
        self.assertTrue(stacked_96k.budget.fits_with_margin)
        self.assertEqual(
            stacked_96k.env["STRATA_MIX_PREFILL_CHUNK"],
            str(stacked_96k.budget.prefill_chunk),
        )
        self.assertEqual(stacked_96k.env["STRATA_HC_Q8"], "0")
        self.assertEqual(stacked_96k.env["STRATA_KV_FP8"], "0")

        # 192K on linux-display: tight headroom -> adding 288 MiB floors chunk at 256 and flags margin breach
        base_192k_disp = build_mix_serve_plan(
            binary_path="/opt/strata/strata-mix",
            model_path="/models/Qwen4-35B-A3B-mix-s.mix",
            ple_path="/models/ple.gguf",
            n_ctx=196608,
            kv_format="auto",
            os_profile="linux-display",
        )
        stacked_192k_disp = build_mix_serve_plan(
            binary_path="/opt/strata/strata-mix",
            model_path="/models/Qwen4-35B-A3B-mix-s.mix",
            ple_path="/models/ple.gguf",
            n_ctx=196608,
            kv_format="auto",
            os_profile="linux-display",
            loras=stacked_loras,
        )
        self.assertTrue(base_192k_disp.budget.fits_with_margin)
        self.assertEqual(stacked_192k_disp.budget.lora_vram_mib, 288.0)
        self.assertAlmostEqual(
            stacked_192k_disp.budget.resident_mib - base_192k_disp.budget.resident_mib,
            288.0,
            places=2,
        )
        self.assertEqual(stacked_192k_disp.budget.prefill_chunk, 256)
        self.assertFalse(stacked_192k_disp.budget.fits_with_margin)

        # 192K on linux-headless: steps down prefill_chunk (1536 -> 512) while keeping 512 MiB safety margin
        base_192k_hl = compute_mix_vram_budget(
            n_ctx=196608, kv_format="k8v4", os_profile="linux-headless"
        )
        stacked_192k_hl = compute_mix_vram_budget(
            n_ctx=196608,
            kv_format="k8v4",
            os_profile="linux-headless",
            lora_vram_mib=288.0,
        )
        self.assertLess(stacked_192k_hl.prefill_chunk, base_192k_hl.prefill_chunk)
        self.assertTrue(stacked_192k_hl.fits_with_margin)
        self.assertLessEqual(stacked_192k_hl.estimated_peak_mib, 15872.0 - 512.0)

    def test_lora_vram_explicit_override_and_existing_file_size(self) -> None:
        # Explicit vram_mib override via LoraAdapterSpec and dict
        explicit_specs = [
            LoraAdapterSpec("/models/omp-v3.gguf", scale=1.0, vram_mib=120.5),
            {"path": "/models/unknown.gguf", "scale": 0.5, "vram_mib": 79.5},
        ]
        self.assertEqual(estimate_lora_vram_mib(explicit_specs), 200.0)

        # Existing file size estimation (size_bytes / 1048576.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            lora_file = Path(tmpdir) / "real-adapter.gguf"
            # Exactly 12 MiB
            lora_file.write_bytes(b"\x00" * (12 * 1048576))
            self.assertEqual(estimate_lora_vram_mib([str(lora_file)]), 12.0)
            # Explicit vram_mib takes precedence over on-disk file size
            self.assertEqual(
                estimate_lora_vram_mib(
                    [LoraAdapterSpec(str(lora_file), scale=1.0, vram_mib=96.0)]
                ),
                96.0,
            )


    def test_alpha_lora_filename_vram_heuristics(self) -> None:
        cases = [
            # japanese-fix / heretic must match BEFORE generic uncensored
            ("Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", 240.0),
            ("Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf", 190.4),
            ("Qwen4-35B-A3B-Cyber-LoRA.gguf", 70.94),
            ("Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf", 3.82),
            ("custom-heretic-v2.gguf", 240.0),
            ("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 48.0),
            ("Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf", 43.0),
            ("qwen4_stem_rft_v4.gguf", 2.0),
            ("qwen4-stem-rft-v4.gguf", 2.0),
            ("qwen4_cot_compress_rft.gguf", 2.0),
            ("qwen4-cot-compress-rft.gguf", 2.0),
            ("Qwen4-35B-A3B-Uncensored-LoRA.gguf", 138.0),
            ("Qwen4_35B_A3B_Uncensored_LoRA.gguf", 138.0),
            ("Qwen4-35B-A3B-Pi-LoRA-f16.gguf", 48.0),
            ("Qwen4_35B_A3B_Pi_LoRA_f16.gguf", 48.0),
            ("unknown-custom-adapter.gguf", 64.0),
        ]
        for fname, expected_mib in cases:
            with self.subTest(fname=fname):
                self.assertEqual(estimate_lora_vram_mib([f"/models/{fname}"]), expected_mib)

    def test_lora_alpha_stack_presets_and_invariants(self) -> None:
        expected_presets = {
            "ja_fix_plus_omp_v3": (2, 288.0),
            "ja_fix_omp_swiftfly_stem": (4, 333.0),
            "ja_fix_omp_coding_max": (5, 381.0),
            "ja_fix_omp_all_alpha": (7, 521.0),
            "ja_lite_omp_antislop": (5, 110.0),
            "ja_heretic_v3_omp_antislop": (6, 300.4),
            "ja_cyber_coding_uncensored": (6, 242.94),
            "ja_atomic_uncensored_repair": (5, 212.14),
            "all_in_one_super_lora": (9, 394.22),
        }
        self.assertEqual(set(LORA_ALPHA_STACK_PRESETS.keys()), set(expected_presets.keys()))

        for preset_id, (expected_count, expected_vram) in expected_presets.items():
            with self.subTest(preset=preset_id):
                preset = LORA_ALPHA_STACK_PRESETS[preset_id]
                self.assertEqual(preset["id"], preset_id)
                self.assertEqual(preset["estimated_vram_mib"], expected_vram)
                loras = preset["loras"]
                self.assertEqual(len(loras), expected_count)
                self.assertEqual(estimate_lora_vram_mib(loras), expected_vram)

                plan = build_mix_serve_plan(
                    binary_path="/opt/strata/strata-mix",
                    model_path="/models/Qwen4-35B-A3B-mix-s.mix",
                    ple_path="/models/ple.gguf",
                    n_ctx=32768,
                    kv_format="auto",
                    os_profile="linux-display",
                    loras=loras,
                    base_env={"STRATA_DRIVE_TEMP": "/tmp/forbidden"},
                )
                self.assertEqual(plan.budget.lora_vram_mib, expected_vram)
                self.assertTrue(plan.budget.fits_with_margin)
                self.assertLessEqual(plan.budget.estimated_peak_mib, 15360.0 - 512.0)
                self.assertNotIn("STRATA_DRIVE_TEMP", plan.env)
                self.assertEqual(plan.env["STRATA_HC_Q8"], "0")
                self.assertEqual(plan.env["STRATA_KV_FP8"], "0")
                self.assertEqual(plan.env["STRATA_HIP_SAFE_CAP_MIB"], "15360")

        # Verify exact scales on multi-adapter presets
        self.assertEqual(
            [sp.scale for sp in LORA_ALPHA_STACK_PRESETS["ja_fix_omp_swiftfly_stem"]["loras"]],
            [1.0, 0.8, 0.7, 0.5],
        )
        self.assertEqual(
            [sp.scale for sp in LORA_ALPHA_STACK_PRESETS["ja_fix_omp_coding_max"]["loras"]],
            [1.0, 0.7, 0.6, 0.5, 0.5],
        )
        self.assertEqual(
            [sp.scale for sp in LORA_ALPHA_STACK_PRESETS["ja_fix_omp_all_alpha"]["loras"]],
            [1.0, 0.6, 0.5, 0.5, 0.5, 0.4, 0.35],
        )
        self.assertEqual(
            [sp.scale for sp in LORA_ALPHA_STACK_PRESETS["ja_heretic_v3_omp_antislop"]["loras"]],
            [1.0, 1.0, 0.8, 1.0, 0.5, 0.8],
        )
        self.assertEqual(
            [sp.scale for sp in LORA_ALPHA_STACK_PRESETS["ja_cyber_coding_uncensored"]["loras"]],
            [1.0, 1.0, 0.7, 0.6, 0.5, 0.5],
        )
        self.assertEqual(
            [sp.scale for sp in LORA_ALPHA_STACK_PRESETS["ja_atomic_uncensored_repair"]["loras"]],
            [1.0, 1.0, 1.0, 0.8, 1.0],
        )
        self.assertEqual(
            LORA_ALPHA_STACK_PRESETS["ja_heretic_v3_omp_antislop"]["estimated_q8_0_vram_mib"],
            159.59,
        )
        self.assertEqual(
            LORA_ALPHA_STACK_PRESETS["ja_cyber_coding_uncensored"]["estimated_q8_0_vram_mib"],
            129.06,
        )
        self.assertEqual(
            LORA_ALPHA_STACK_PRESETS["ja_atomic_uncensored_repair"]["estimated_q8_0_vram_mib"],
            112.7,
        )
        super_preset = LORA_ALPHA_STACK_PRESETS["all_in_one_super_lora"]
        self.assertEqual(
            [sp.scale for sp in super_preset["loras"]],
            [1.0, 1.0, 1.0, 0.8, 1.0, 0.6, 0.5, 0.5, 0.8],
        )
        self.assertEqual(super_preset["estimated_q8_0_vram_mib"], 209.43)
        self.assertEqual(super_preset["recommended_merge_method"], "knots")
        self.assertEqual(super_preset["recommended_out_dtype"], "q8_0")

    def test_vetted_uncensored_lora_catalog_contract(self) -> None:
        expected_ids = {
            "japanese_fix_lite",
            "antislop_v2",
            "heretic_v3",
            "cyber_uncensored",
            "atomic_uncensored",
            "atomic_repair",
            "uncensored_r2_gguf",
        }
        self.assertEqual(set(VETTED_LORA_ADAPTERS.keys()), expected_ids)

        expected_uncensored = {
            "heretic_v3": (
                "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF",
                "Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf",
                190.4,
                101.15,
                "uncensored",
            ),
            "cyber_uncensored": (
                "sergiogmn/Qwen4-35B-A3B-Cyber-GGUF",
                "Qwen4-35B-A3B-Cyber-LoRA.gguf",
                70.94,
                37.69,
                "uncensored",
            ),
            "atomic_uncensored": (
                "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
                "Qwen4-35B-A3B-Uncensored-LoRA.gguf",
                102.32,
                54.36,
                "uncensored",
            ),
            "atomic_repair": (
                "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
                "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf",
                3.82,
                2.03,
                "repair",
            ),
            "uncensored_r2_gguf": (
                "ZeroWw/Qwen4-35B-A3B-Uncensored-LoRA-GGUF",
                "Qwen4-35B-A3B-Uncensored-LoRA.gguf",
                65.87,
                34.99,
                "uncensored",
            ),
        }
        for key, (repo, fname, vram, q8_vram, category) in expected_uncensored.items():
            with self.subTest(adapter=key):
                entry = VETTED_LORA_ADAPTERS[key]
                self.assertEqual(entry["id"], key)
                self.assertEqual(entry["repo"], repo)
                self.assertEqual(entry["filename"], fname)
                self.assertEqual(entry["scale"], 1.0)
                self.assertEqual(entry["estimated_vram_mib"], vram)
                self.assertEqual(entry["estimated_q8_0_vram_mib"], q8_vram)
                self.assertEqual(round(vram * Q8_0_BYTES_RATIO, 2), q8_vram)
                self.assertEqual(entry["category"], category)
                self.assertTrue(str(entry["notes"]).strip())

        self.assertEqual(
            VETTED_LORA_ADAPTERS["heretic_v3"]["hf_path"],
            "lora/Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf",
        )




class Track7DynamicLoraRoutingTests(unittest.TestCase):
    def test_task_lora_route_profiles_cover_all_seven_intents(self) -> None:
        expected_intents = {
            "vision",
            "coding",
            "math_stem",
            "japanese_chat",
            "uncensored_creative",
            "fast_reasoning",
            "full_synergy",
        }
        self.assertEqual(set(TASK_LORA_ROUTE_PROFILES.keys()), expected_intents)
        self.assertEqual(TASK_LORA_ROUTE_PROFILES["vision"]["stem_rft_v4"], 0.0)

    def test_classify_prompt_task_intent_deterministic_routing(self) -> None:
        # Vision via has_images flag or multimodal image_url block
        self.assertEqual(
            classify_prompt_task_intent([{"role": "user", "content": "Describe this"}], has_images=True),
            "vision",
        )
        self.assertEqual(
            classify_prompt_task_intent(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What is in this chart?"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                        ],
                    }
                ]
            ),
            "vision",
        )

        # Coding via code fence / stacktrace / git diff
        self.assertEqual(
            classify_prompt_task_intent([{"role": "user", "content": "Fix this:\n```python\ndef foo(): pass\n```"}]),
            "coding",
        )
        self.assertEqual(
            classify_prompt_task_intent("Traceback (most recent call last): TypeError: bad arg"),
            "coding",
        )
        self.assertEqual(
            classify_prompt_task_intent("Review this git diff for regressions"),
            "coding",
        )

        # Math / STEM via LaTeX or theorem/proof keywords
        self.assertEqual(
            classify_prompt_task_intent(r"Evaluate $$\frac{d}{dx} x^3$$ and prove that it is monotonic."),
            "math_stem",
        )
        self.assertEqual(
            classify_prompt_task_intent("Compute the eigenvalues of this symmetric matrix."),
            "math_stem",
        )

        # Fast reasoning
        self.assertEqual(
            classify_prompt_task_intent("Think step by step and give a concise summary."),
            "fast_reasoning",
        )

        # Uncensored creative
        self.assertEqual(
            classify_prompt_task_intent("Write a story about a starship navigator."),
            "uncensored_creative",
        )

        # Japanese prose
        self.assertEqual(
            classify_prompt_task_intent("今日の天気と東京のおすすめのカフェを教えてください。"),
            "japanese_chat",
        )

        # General fallback
        self.assertEqual(
            classify_prompt_task_intent("Hello, how are you today?"),
            "full_synergy",
        )

    def test_compute_routed_lora_scales_and_vision_stem_zeroing(self) -> None:
        all_alpha = LORA_ALPHA_STACK_PRESETS["ja_fix_omp_all_alpha"]["loras"]
        vision_updates = compute_routed_lora_scales(all_alpha, "vision")
        self.assertEqual(len(vision_updates), 7)
        # Index 3 is qwen4_stem_rft_v4.gguf -> must be 0.0 on vision
        self.assertIn((3, 0.0), vision_updates)
        self.assertIn((0, 1.0), vision_updates)

        # Custom overrides by index and role name take precedence
        coding_updates = compute_routed_lora_scales(
            all_alpha,
            "coding",
            custom_overrides={0: 0.9, "pi_lora": 0.95},
        )
        update_map = dict(coding_updates)
        self.assertAlmostEqual(update_map[0], 0.9, places=4)
        self.assertAlmostEqual(update_map[5], 0.95, places=4)

        with self.assertRaises(ValueError):
            compute_routed_lora_scales(all_alpha, "unknown_intent")
        with self.assertRaises(ValueError):
            compute_routed_lora_scales(all_alpha, "coding", custom_overrides={0: -0.5})

    def test_compute_lora_synergy_metrics(self) -> None:
        empty_metrics = compute_lora_synergy_metrics([], os_profile="win11-wddm")
        self.assertEqual(empty_metrics["vram_mib"], 0.0)
        self.assertEqual(empty_metrics["q8_0_savings_mib"], 0.0)
        self.assertEqual(empty_metrics["fused_kernel_gain"], 1.0)
        self.assertEqual(empty_metrics["multiplicative_synergy_index"], 1.0)
        self.assertEqual(empty_metrics["safe_cap_mib"], 14848)
        self.assertTrue(empty_metrics["fits_with_margin"])

        all_alpha = LORA_ALPHA_STACK_PRESETS["ja_fix_omp_all_alpha"]["loras"]
        metrics = compute_lora_synergy_metrics(all_alpha, os_profile="win11-wddm")
        self.assertEqual(metrics["os_profile"], "win11-wddm")
        self.assertEqual(metrics["safe_cap_mib"], 14848)
        self.assertEqual(metrics["total_adapters"], 7)
        self.assertEqual(metrics["active_adapters"], 7)
        self.assertAlmostEqual(float(metrics["vram_mib"]), 521.0, places=2)
        self.assertGreater(float(metrics["q8_0_savings_mib"]), 200.0)
        self.assertAlmostEqual(float(metrics["q8_0_savings_pct"]), 46.88, places=1)
        self.assertGreater(float(metrics["fused_kernel_gain"]), 1.4)
        self.assertGreater(float(metrics["multiplicative_synergy_index"]), 2.0)
        self.assertTrue(metrics["fits_with_margin"])
        self.assertIn("uncensored_conflict", metrics)
        self.assertFalse(metrics["uncensored_conflict"]["has_conflict"])

    def test_route_profiles_include_heretic_v3_and_cyber_uncensored(self) -> None:
        expected_pairs = {
            "vision": (0.5, 0.0),
            "coding": (0.0, 1.0),
            "math_stem": (0.5, 0.0),
            "japanese_chat": (1.0, 0.0),
            "uncensored_creative": (1.0, 0.0),
            "fast_reasoning": (0.8, 0.0),
            "full_synergy": (1.0, 0.0),
        }
        for intent, (exp_heretic_v3, exp_cyber) in expected_pairs.items():
            with self.subTest(intent=intent):
                profile = TASK_LORA_ROUTE_PROFILES[intent]
                self.assertEqual(profile["heretic_v3"], exp_heretic_v3)
                self.assertEqual(profile["cyber_uncensored"], exp_cyber)

        heretic_stack = LORA_ALPHA_STACK_PRESETS["ja_heretic_v3_omp_antislop"]["loras"]
        self.assertEqual(dict(compute_routed_lora_scales(heretic_stack, "coding"))[1], 0.0)
        self.assertEqual(dict(compute_routed_lora_scales(heretic_stack, "japanese_chat"))[1], 1.0)
        self.assertEqual(dict(compute_routed_lora_scales(heretic_stack, "fast_reasoning"))[1], 0.8)

        cyber_stack = LORA_ALPHA_STACK_PRESETS["ja_cyber_coding_uncensored"]["loras"]
        self.assertEqual(dict(compute_routed_lora_scales(cyber_stack, "coding"))[1], 1.0)
        self.assertEqual(dict(compute_routed_lora_scales(cyber_stack, "japanese_chat"))[1], 0.0)

    def test_detect_double_uncensoring_conflict_and_synergy_integration(self) -> None:
        # Conflict: >= 2 distinct uncensoring adapters with scale > 0.5
        conflict = detect_double_uncensoring_conflict(
            [
                LoraAdapterSpec("Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf", 1.0),
                LoraAdapterSpec("Qwen4-35B-A3B-Cyber-LoRA.gguf", 0.8),
            ]
        )
        self.assertTrue(conflict["has_conflict"])
        self.assertEqual(
            conflict["adapters"],
            [
                "Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf",
                "Qwen4-35B-A3B-Cyber-LoRA.gguf",
            ],
        )
        self.assertTrue(str(conflict["warning"]).strip())
        self.assertEqual(
            conflict["recommendation"],
            "Keep one primary uncensored adapter (e.g., heretic_v3 at 1.0) "
            "and disable or lower secondary uncensored adapters to <= 0.35.",
        )

        # Conflict with abliterated + heretic-v2
        conflict_ablit = detect_double_uncensoring_conflict(
            [
                LoraAdapterSpec("Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", 1.0),
                LoraAdapterSpec("Qwen4-35B-A3B-Abliterated-LoRA.gguf", 0.6),
            ]
        )
        self.assertTrue(conflict_ablit["has_conflict"])

        # No conflict when secondary uncensoring adapter is <= 0.5
        no_conflict_low = detect_double_uncensoring_conflict(
            [
                LoraAdapterSpec("Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf", 1.0),
                LoraAdapterSpec("Qwen4-35B-A3B-Uncensored-LoRA.gguf", 0.35),
            ]
        )
        self.assertFalse(no_conflict_low["has_conflict"])

        # No conflict when repair-lora is paired with uncensored-lora (repair-lora excluded)
        no_conflict_repair = detect_double_uncensoring_conflict(
            LORA_ALPHA_STACK_PRESETS["ja_atomic_uncensored_repair"]["loras"]
        )
        self.assertFalse(no_conflict_repair["has_conflict"])

        # All flagship & new presets are conflict-free (heretic_v3 single pillar, atomic_repair exempt)
        for pid in (
            "ja_heretic_v3_omp_antislop",
            "ja_cyber_coding_uncensored",
            "ja_atomic_uncensored_repair",
            "all_in_one_super_lora",
        ):
            with self.subTest(preset=pid):
                res = detect_double_uncensoring_conflict(LORA_ALPHA_STACK_PRESETS[pid]["loras"])
                self.assertFalse(res["has_conflict"])

        super_conflict = detect_double_uncensoring_conflict(
            LORA_ALPHA_STACK_PRESETS["all_in_one_super_lora"]["loras"]
        )
        self.assertFalse(super_conflict["has_conflict"])
        self.assertEqual(
            super_conflict["adapters"],
            ["Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf"],
        )

        # compute_lora_synergy_metrics surfaces uncensored_conflict and raises risk to high
        metrics = compute_lora_synergy_metrics(
            [
                LoraAdapterSpec("Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf", 1.0),
                LoraAdapterSpec("Qwen4-35B-A3B-Uncensored-LoRA.gguf", 1.0),
            ],
            os_profile="linux-display",
        )
        self.assertTrue(metrics["uncensored_conflict"]["has_conflict"])
        self.assertEqual(metrics["interference_risk"], "high")
        self.assertTrue(any("Double-uncensoring conflict" in str(w) for w in metrics["warnings"]))


    def test_build_super_lora_cli_command(self) -> None:
        self.assertEqual(
            build_super_lora_cli_command(),
            "python3 scripts/mix_lora_tool.py build-super-lora "
            "--preset all_in_one_super_lora --method knots --norm-cap-ratio 1.35 "
            "--sparse-layer-boost 1.15 --svd-energy 0.99 --out-dtype q8_0 "
            "--q8-refine-iters 2 --prune-threshold 0.0001",
        )
        self.assertEqual(
            build_super_lora_cli_command(
                rank_budget_mib=180.0,
                output_path="/models/Qwen4-Super-LoRA-Q8_0.gguf",
                q8_refine_iters=3,
                prune_threshold=5e-4,
            ),
            "python3 scripts/mix_lora_tool.py build-super-lora "
            "--preset all_in_one_super_lora --method knots --norm-cap-ratio 1.35 "
            "--sparse-layer-boost 1.15 --svd-energy 0.99 --out-dtype q8_0 "
            "--q8-refine-iters 3 --prune-threshold 0.0005 "
            "--rank-budget-mib 180 -o /models/Qwen4-Super-LoRA-Q8_0.gguf",
        )
        # f16 omits --q8-refine-iters while keeping --prune-threshold
        self.assertEqual(
            build_super_lora_cli_command(
                preset_id="ja_heretic_v3_omp_antislop",
                method="linear",
                out_dtype="f16",
                svd_energy=0.95,
                norm_cap_ratio=1.25,
                sparse_layer_boost=1.0,
                output_path="out/merged.gguf",
            ),
            "python3 scripts/mix_lora_tool.py build-super-lora "
            "--preset ja_heretic_v3_omp_antislop --method linear --norm-cap-ratio 1.25 "
            "--sparse-layer-boost 1 --svd-energy 0.95 --out-dtype f16 "
            "--prune-threshold 0.0001 -o out/merged.gguf",
        )
        # Zero values allowed to disable refinement/pruning explicitly
        self.assertEqual(
            build_super_lora_cli_command(q8_refine_iters=0, prune_threshold=0.0),
            "python3 scripts/mix_lora_tool.py build-super-lora "
            "--preset all_in_one_super_lora --method knots --norm-cap-ratio 1.35 "
            "--sparse-layer-boost 1.15 --svd-energy 0.99 --out-dtype q8_0 "
            "--q8-refine-iters 0 --prune-threshold 0",
        )

        with self.assertRaises(ValueError):
            build_super_lora_cli_command(preset_id="nonexistent_preset")
        with self.assertRaises(ValueError):
            build_super_lora_cli_command(method="invalid_method")
        with self.assertRaises(ValueError):
            build_super_lora_cli_command(out_dtype="fp8")
        with self.assertRaises(ValueError):
            build_super_lora_cli_command(svd_energy=0.0)
        with self.assertRaises(ValueError):
            build_super_lora_cli_command(svd_energy=1.5)
        with self.assertRaises(ValueError):
            build_super_lora_cli_command(norm_cap_ratio=0.0)
        with self.assertRaises(ValueError):
            build_super_lora_cli_command(sparse_layer_boost=-1.0)
        with self.assertRaises(ValueError):
            build_super_lora_cli_command(rank_budget_mib=0.0)
        with self.assertRaises(ValueError):
            build_super_lora_cli_command(q8_refine_iters=-1)
        with self.assertRaises(ValueError):
            build_super_lora_cli_command(q8_refine_iters=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_super_lora_cli_command(prune_threshold=-1e-4)

    def test_build_verify_super_lora_cli_command(self) -> None:
        self.assertEqual(
            build_verify_super_lora_cli_command("/models/super-q8_0.gguf"),
            "python3 scripts/mix_lora_tool.py verify-super-lora "
            "/models/super-q8_0.gguf --os-profile ubuntu_2404_display",
        )
        self.assertEqual(
            build_verify_super_lora_cli_command(
                "out/merged.gguf",
                os_profile="windows_11_wddm",
            ),
            "python3 scripts/mix_lora_tool.py verify-super-lora "
            "out/merged.gguf --os-profile windows_11_wddm",
        )
        self.assertEqual(
            build_verify_super_lora_cli_command(
                "out/merged.gguf",
                os_profile="linux-headless",
            ),
            "python3 scripts/mix_lora_tool.py verify-super-lora "
            "out/merged.gguf --os-profile linux-headless",
        )
        with self.assertRaises(ValueError):
            build_verify_super_lora_cli_command("")
        with self.assertRaises(ValueError):
            build_verify_super_lora_cli_command("   ")
        with self.assertRaises(ValueError):
            build_verify_super_lora_cli_command("/models/super.gguf", os_profile="unknown_os")

    def test_build_auto_tune_super_lora_cli_command(self) -> None:
        self.assertEqual(
            build_auto_tune_super_lora_cli_command(),
            "python3 scripts/bench_mix_lora.py --auto-tune-super-lora "
            "--preset all_in_one_super_lora --os-profile ubuntu_2404_display",
        )
        self.assertEqual(
            build_auto_tune_super_lora_cli_command(
                preset_id="ja_heretic_v3_omp_antislop",
                os_profile="windows_11_wddm",
            ),
            "python3 scripts/bench_mix_lora.py --auto-tune-super-lora "
            "--preset ja_heretic_v3_omp_antislop --os-profile windows_11_wddm",
        )
        with self.assertRaises(ValueError):
            build_auto_tune_super_lora_cli_command(preset_id="nonexistent_preset")
        with self.assertRaises(ValueError):
            build_auto_tune_super_lora_cli_command(os_profile="unknown_os")


    def test_linux_rocm_default_on_winners_respect_explicit_zero_opt_out(self) -> None:
        plan_default = build_mix_serve_plan(
            binary_path="/opt/strata/strata-mix",
            model_path="/mnt/k-drive/mix-s.mix",
            ple_path="/mnt/k-drive/ple.gguf",
            os_profile="linux-display",
        )
        self.assertEqual(plan_default.env.get("HIP_FORCE_DEV_KERNARG"), "1")
        self.assertEqual(plan_default.env.get("HSA_NO_SCRATCH_RECLAIM"), "1")

        plan_optout = build_mix_serve_plan(
            binary_path="/opt/strata/strata-mix",
            model_path="/mnt/k-drive/mix-s.mix",
            ple_path="/mnt/k-drive/ple.gguf",
            os_profile="linux-headless",
            base_env={
                "HIP_FORCE_DEV_KERNARG": "0",
                "HSA_NO_SCRATCH_RECLAIM": "0",
            },
        )
        self.assertEqual(plan_optout.env.get("HIP_FORCE_DEV_KERNARG"), "0")
        self.assertEqual(plan_optout.env.get("HSA_NO_SCRATCH_RECLAIM"), "0")


if __name__ == "__main__":
    unittest.main()
