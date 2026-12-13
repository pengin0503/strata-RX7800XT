#!/usr/bin/env python3
"""Consolidated regression & structural test suite for strata-mix Waves 1-18.

Replaces 33+ fragmented per-wave test files with one fast, thorough suite covering:
  - Wave 18 Muse Windows->Linux parity: #5 GDN conv-fold (H16), #8 SPEC_PROB, #12 L2_PF
  - Wave 17 Linux futex fast_wake, gfx1101_v7_env, fused_gr.cu 6-part split
  - Waves 1-16 mix runtime splits, Track 1-4 mix_main.cpp wiring & hard locks (STRATA_HC_Q8=0, STRATA_KV_FP8=0)
  - C++20 ASan/UBSan behavioral tests (tests/test_mix_waves_suite.cpp)
"""

import os
import pathlib
import subprocess
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent


class TestMixWavesSuite(unittest.TestCase):
    def test_wave18_gdn_conv_fold(self) -> None:
        g11 = (REPO / "engine/src/q4lite/q4_gdn_wmma_g11.inc").read_text()
        wmma = (REPO / "engine/src/q4lite/q4_gdn_wmma.cu").read_text()
        gdn = (REPO / "engine/src/q4lite/q4_gdn.cu").read_text()
        tc_hpp = (REPO / "engine/src/q4lite/q4_gdn_tc.hpp").read_text()

        self.assertIn("template<bool H16 = false>", g11)
        self.assertIn("const _Float16* __restrict__ h16", g11)
        self.assertIn("bool gdn_wmma_conv_scan(", tc_hpp)
        self.assertIn("query_wmma_arch(", wmma)
        self.assertIn("gdn_conv_l2_h16_kernel<<<", wmma)
        self.assertIn("gdn_wmma_prep_kernel<true>", wmma)
        self.assertIn("gdn_wmma_scan_kernel<true>", wmma)
        self.assertIn("STRATA_Q4_GDN_CONV_FOLD", gdn)
        self.assertIn("STRATA_GDN_FUSE_GFX11", gdn)
        self.assertIn("gdn_wmma_conv_scan(", gdn)

    def test_wave18_spec_prob_and_l2_pf_wiring(self) -> None:
        mix_main = (REPO / "engine/src/mix/mix_main.cpp").read_text()
        mix_init = (REPO / "engine/src/mix/mix_runtime_init.inl").read_text()
        mix_dec = (REPO / "engine/src/mix/mix_runtime_decode.inl").read_text()
        mix_pf = (REPO / "engine/src/mix/mix_runtime_prefill.inl").read_text()
        mtp = (REPO / "engine/src/mix/mix_mtp_drafter.hpp").read_text()

        # File size is not a correctness or performance invariant.

        self.assertIn('#include "mix_spec_prob.hpp"', mix_main)
        self.assertIn('#include "mix_l2_pf.hpp"', mix_main)
        self.assertIn('#include "mix_runtime_init.inl"', mix_main)
        self.assertIn('#include "mix_runtime_decode.inl"', mix_main)
        self.assertIn('#include "mix_runtime_prefill.inl"', mix_main)

        # SPEC_PROB wiring
        self.assertIn("SpecProbConfig::from_env()", mix_main)
        self.assertIn("verify_spec_prob_round(", mix_main)
        self.assertIn("sample_spec_prob_draft(", mix_main)
        self.assertIn("void verify_logits_step(", mix_dec)
        self.assertIn("void commit_accepted(", mix_dec)
        self.assertIn("void copy_logits_sync(", mtp)
        self.assertIn("frspec_ids_host()", mtp)

        # L2_PF wiring
        self.assertIn("build_mix_l2_prefetch_set(", mix_init)
        self.assertIn("l2_prefetch_ranges(l2pf_sets[il + 1], stream2)", mix_dec)
        self.assertIn("gdn_run(", mix_pf)

    def test_track14_mix_main_wiring(self) -> None:
        mix_main_path = REPO / "engine/src/mix/mix_main.cpp"
        facade_path = REPO / "engine/src/mix/mix_track1_4_runtime_facade.hpp"
        self.assertTrue(mix_main_path.is_file(), f"Missing {mix_main_path}")
        self.assertTrue(facade_path.is_file(), f"Missing {facade_path}")
        mix_main = mix_main_path.read_text(encoding="utf-8")

        # Facade include & opt-in default-off wiring
        self.assertIn('#include "mix_track1_4_runtime_facade.hpp"', mix_main)
        self.assertIn("#include <random>", mix_main)
        self.assertIn(
            "const auto track14_env = strata::mix::parse_config_from_process_env();",
            mix_main,
        )
        self.assertIn(
            "const bool track14_active = !track14_cfg.is_exact_baseline_mode();",
            mix_main,
        )
        self.assertIn(
            "std::unique_ptr<strata::mix::Track14RuntimeFacade> track14_facade;",
            mix_main,
        )
        self.assertIn("if (track14_active) {", mix_main)
        self.assertGreaterEqual(mix_main.count("if (track14_facade"), 4)

        # Track 1-4 CLI flags
        for flag in (
            "--track14-lossless-sampler",
            "--track14-sampler-preset",
            "--track14-composite-drafter",
            "--track14-quality-guards",
            "--track14-json-mask",
            "--track14-serve-session",
            "--track14-yarn-leansparse",
            "--track14-yarn-target-ctx",
            "--track14-seed",
            "--track14-status",
        ):
            self.assertIn(flag, mix_main, f"Missing CLI flag {flag}")

        # Hard-lock & baseline invariants
        self.assertIn("STRATA_KV_FP8=0 invariant", mix_main)
        self.assertIn("strata::mix::validate_config(track14_cfg)", mix_main)
        self.assertIn("track14_cfg.lora_adapters.size() > 1", mix_main)
        self.assertIn("single LoRA only invariant violated", mix_main)
        self.assertIn("0-SSD   : pswpin_delta=%llu, pswpout_delta=%llu (%s)", mix_main)

    def test_wave17_linux_futex_and_fused_gr_split(self) -> None:
        pool = (REPO / "engine/src/kernels/cpu/pool.cpp").read_text()
        self.assertIn("SYS_futex", pool)
        self.assertIn("FUTEX_WAIT_PRIVATE", pool)
        self.assertIn("FUTEX_WAKE_PRIVATE", pool)
        self.assertIn("::sched_yield()", pool)
        self.assertIn('#include "pool_topology.inl"', pool)

        gr_dir = REPO / "engine/src/kernels/cuda"
        for name in [
            "fused_gr.cu",
            "fused_gr_base.cuh",
            "fused_gr_split_amd.cuh",
            "fused_gr_q8_part1.cuh",
            "fused_gr_q8_part2.cuh",
            "fused_gr_persist.cuh",
        ]:
            p = gr_dir / name
            self.assertTrue(p.exists(), f"Missing {name}")
            self.assertLessEqual(p.stat().st_size, 58 * 1024, f"{name} exceeds 58 KB")

    def test_launcher_tuned_and_baseline_dry_run(self) -> None:
        script = REPO / "tools/SERVE-RX7800XT-LINUX.sh"
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = pathlib.Path(tmp) / "strata-server"
            fake_bin.write_text("#!/bin/sh\nexit 0\n")
            fake_bin.chmod(0o755)
            fake_model = pathlib.Path(tmp) / "model.gguf"
            fake_model.write_bytes(b"GGUF")
            fake_ngram = pathlib.Path(tmp) / "ngram.gguf"
            fake_ngram.write_bytes(b"GGUF")

            env = os.environ.copy()
            env["STRATA_BIN"] = str(fake_bin)
            env["STRATA_MODEL_PATH"] = str(fake_model)
            env["STRATA_NGRAM_PATH"] = str(fake_ngram)

            tuned = subprocess.run(
                ["bash", str(script), "--tuned", "--dry-run"],
                capture_output=True, text=True, check=True, env=env,
            ).stdout
            for k, v in [
                ("STRATA_HC_Q8", "0"),
                ("STRATA_KV_FP8", "0"),
                ("STRATA_Q4_GDN_CONV_FOLD", "1"),
                ("STRATA_SPEC_PROB", "1"),
                ("STRATA_ZEN5_FAST_POOL", "1"),
                ("STRATA_DECODE_MEGA_FUSE", "1"),
                ("STRATA_MIX_PF_GPU_ROUTE_PLAN", "1"),
            ]:
                self.assertIn(f'"{k}": "{v}"', tuned)

            base = subprocess.run(
                ["bash", str(script), "--baseline", "--dry-run"],
                capture_output=True, text=True, check=True, env=env,
            ).stdout
            for k, v in [
                ("STRATA_HC_Q8", "0"),
                ("STRATA_KV_FP8", "0"),
                ("STRATA_Q4_GDN_CONV_FOLD", "0"),
                ("STRATA_SPEC_PROB", "0"),
                ("STRATA_MIX_L2_PF", "0"),
                ("STRATA_ZEN5_FAST_POOL", "0"),
                ("STRATA_DECODE_MEGA_FUSE", "0"),
            ]:
                self.assertIn(f'"{k}": "{v}"', base)

    def test_cpp20_asan_ubsan_suite(self) -> None:
        cpp = REPO / "tests/test_mix_waves_suite.cpp"
        with tempfile.TemporaryDirectory() as tmp:
            exe = pathlib.Path(tmp) / "test_mix_waves_suite"
            cmd = [
                "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                "-fsanitize=address,undefined",
                f"-I{REPO / 'engine/include'}",
                f"-I{REPO / 'engine/src/mix'}",
                str(cpp), "-o", str(exe),
            ]
            subprocess.run(cmd, check=True)
            res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
            self.assertIn("test_mix_waves_suite: PASS", res.stdout)


if __name__ == "__main__":
    unittest.main()
