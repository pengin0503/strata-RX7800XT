"""Wave s11p53 optimization & safety invariant tests (hardware-free)."""
from __future__ import annotations

import os
import re
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "terminal") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "terminal"))

from tools import build_draft_vocab_ja_code as draft_vocab
from terminal.strata_cli.launch import runner as cli_runner


class TestWaveS11P53Optimizations(unittest.TestCase):
    def test_draft_vocab_utf8_cont_opt_in_and_lossless(self) -> None:
        vocab = {
            0: "a",
            1: "b",
            300: "<0xE3>",       # hex byte fallback
            301: "\uFFFD",       # replacement char
            302: "\u00E3",       # raw 0x80..0xFF byte-level BPE marker
            303: "\uFF71",       # halfwidth katakana (FF00-FFEF)
            304: "あ",
            305: "한",           # Hangul (excluded)
            151643: "<|endoftext|>",
        }
        # Default (protect_utf8_cont=False) keeps existing behavior
        sel_default = draft_vocab.select_ja_code_draft_vocab(
            vocab, target_size=64, vocab_size=248_320, protect_utf8_cont=False
        )
        self.assertIn(151643, sel_default)
        self.assertIn(304, sel_default)
        self.assertNotIn(305, sel_default)

        # Opt-in protect_utf8_cont=True protects 300, 301, 302, 303
        sel_prot = draft_vocab.select_ja_code_draft_vocab(
            vocab, target_size=64, vocab_size=248_320, protect_utf8_cont=True
        )
        for tid in (0, 1, 300, 301, 302, 303, 304, 151643):
            self.assertIn(tid, sel_prot)
        self.assertNotIn(305, sel_prot)

        cov = draft_vocab.verify_lossless_coverage(sel_prot, vocab, vocab_size=248_320)
        self.assertTrue(cov["lossless_ok"])
        self.assertEqual(cov["missing_byte_ids"], [])
        self.assertEqual(cov["missing_utf8_cont_ids"], [])

    def test_zram_device_classification_requires_dev_zram_prefix(self) -> None:
        swaps_fake_file = (
            "Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n"
            "/swap_zram_backup.img                   file            8388604         0               -2\n"
        )
        res = cli_runner.check_linux_zram_swappiness(swaps_text=swaps_fake_file, swappiness=60)
        self.assertEqual(res["zram_devs"], [])
        self.assertEqual(res["disk_devs"], ["/swap_zram_backup.img"])
        self.assertEqual(res["status"], "disk_swap_high_swappiness")

        swaps_real_zram = (
            "Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n"
            "/dev/zram0                              partition       8388604         0               100\n"
        )
        res_ok = cli_runner.check_linux_zram_swappiness(swaps_text=swaps_real_zram, swappiness=150)
        self.assertEqual(res_ok["zram_devs"], ["/dev/zram0"])
        self.assertEqual(res_ok["disk_devs"], [])
        self.assertEqual(res_ok["status"], "ok")

    def test_rocm_ld_library_path_prepended_in_runner(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rocm_lib = os.path.join(td, "lib")
            os.makedirs(rocm_lib, exist_ok=True)
            old_lib = "/usr/local/old_lib"
            with mock.patch.object(cli_runner, "_on_linux", return_value=True), \
                 mock.patch.dict(os.environ, {"ROCM_PATH": td, "LD_LIBRARY_PATH": old_lib}, clear=False):
                r = cli_runner.Runner.__new__(cli_runner.Runner)
                r.components_dir = None
                env = r._env()
                parts = env["LD_LIBRARY_PATH"].split(os.pathsep)
                self.assertEqual(parts[0], rocm_lib)
                self.assertIn(old_lib, parts)

    def test_server_restart_null_proc_and_rocm_prepend_wired(self) -> None:
        srv_txt = (REPO_ROOT / "terminal" / "serve" / "server.py").read_text(encoding="utf-8")
        self.assertIn("if self.proc is not None:", srv_txt)
        self.assertIn("os.pathsep.join(rocm_dirs + [p for p in existing if p not in rocm_dirs])", srv_txt)

    def test_hip_kernels_zero_forbidden_instructions_and_s11p53_guards(self) -> None:
        hip_files = (
            "engine/src/glimmer/hip/glimmer_mckp_q3k_iq3s_gfx1101.hip",
            "engine/src/glimmer/hip/glimmer_attention_gfx1101.hip",
            "engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip",
            "engine/src/glimmer/hip/glimmer_pf64_wave2_gfx1101.hpp",
            "engine/src/glimmer/hip/glimmer_lmhead_w3_gfx1101.hpp",
            "engine/src/glimmer/hip/glimmer_qad_int4_gemm_gfx1101.hip",
        )
        for rel in hip_files:
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            code = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
            code = re.sub(r"//.*?$", "", code, flags=re.M)
            self.assertNotIn("v_dot4_i32_i8", code, f"{rel} must not contain v_dot4_i32_i8 in code")
            self.assertNotIn("asm volatile", code, f"{rel} must not contain raw asm volatile in code")
            self.assertNotIn("static float* s_scratch", code, f"{rel} must not contain static float* s_scratch")

        lmh = (REPO_ROOT / "engine/src/glimmer/hip/glimmer_lmhead_w3_gfx1101.hpp").read_text(encoding="utf-8")
        self.assertIn("STRATA_GLIMMER_LMHEAD_W3_NT", lmh)
        self.assertIn("kDefaultLmheadW3NtWeights = false", lmh)
        self.assertIn("__builtin_nontemporal_load", lmh)


if __name__ == "__main__":
    unittest.main()
