from pathlib import Path
import sys
import unittest

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from glimmer_history_ab import committed_rows, parse_answer, check_kld, arm_env


class HistoryTraceTests(unittest.TestCase):
    def test_external_case_keeps_answer_out_of_both_commands(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import glimmer_history_ab as ab
        with TemporaryDirectory() as tmp:
            prompt, expected = Path(tmp)/"prompt", Path(tmp)/"expected"
            prompt.write_bytes("未使用の入力\r\n".encode())
            expected.write_bytes(b"never-send-this\n")
            args = ["runner", "--axis", "compact", "--model", "m", "--dflash-model", "d",
                    "--files", str(prompt), str(expected), "--kld-only"]
            with patch("sys.argv", args), patch.object(ab, "read_vmstat_swap", return_value=(0, 0)), \
                    patch.object(ab, "read_swap_used_kb", return_value=0), \
                    patch.object(ab, "run", return_value=([1, 2], "never-send-this\n", [[0.0]])) as run:
                ab.main()
                self.assertEqual(run.call_count, 2)
                for call in run.call_args_list:
                    cmd = call.args[0]
                    self.assertEqual(cmd[cmd.index("--prompt")+1], "未使用の入力\r\n")
                    self.assertNotIn("never-send-this", " ".join(cmd))

    def test_compact_uses_history_in_both_arms(self):
        for arm in (0, 1):
            env = arm_env({"STRATA_GLIMMER_HISTORY": "0", "STRATA_SPEC_COMPACT_PROMPT": "1"},
                          "compact", arm)
            self.assertEqual(env["STRATA_GLIMMER_HISTORY"], "1")
            self.assertEqual(env["STRATA_SPEC_COMPACT_PROMPT"], str(arm))

    def test_ar_axis_only_removes_candidate_draft(self):
        from glimmer_history_ab import case_command
        from types import SimpleNamespace
        args = SimpleNamespace(axis="ar", case="quote", binary="new", reference_binary="old",
                               model="m", dflash_model="draft")
        a, b = (case_command(args, i) for i in (0, 1))
        self.assertIn("--dflash-model", a)
        self.assertNotIn("--dflash-model", b)
        self.assertEqual(b[b.index("--dflash2")+1], "off")
        for arm in (0, 1):
            self.assertEqual(arm_env({}, "ar", arm)["STRATA_GLIMMER_HISTORY"], "0")

    def test_prefill_axes(self):
        for axis in ("bn128", "q4k_xor", "prefill"):
            for arm in (0, 1):
                env = arm_env({"STRATA_GLIMMER_Q4K_NT_STAGGER": "1"}, axis, arm)
                self.assertEqual(env["STRATA_GLIMMER_Q4K_NT_STAGGER"], "0")
                self.assertEqual(env["STRATA_GLIMMER_Q4K_XOR"], "0" if axis == "bn128" else str(arm))
                self.assertEqual(env["STRATA_GLIMMER_PREFILL_BN128"], "1" if axis == "q4k_xor" else str(arm))

    def test_bn128_controls(self):
        for arm in (0, 1):
            env = arm_env({"STRATA_GLIMMER_PF64_W2": "1"}, "bn128", arm)
            self.assertEqual(env["STRATA_GLIMMER_PREFILL_BN128"], str(arm))
            self.assertEqual(env["STRATA_GLIMMER_PF64_W2"], "0")
            self.assertEqual(env["STRATA_GLIMMER_XXS_XOR"], "1")
            self.assertEqual(env["STRATA_GLIMMER_IQ3S_PF128"], "1")

    def test_dump_only_rejects_different_text(self):
        from unittest.mock import patch
        import glimmer_history_ab as ab
        args = ["runner", "--axis", "xxs_xor", "--case", "middle8k", "--kld-only",
                "--model", "model", "--dflash-model", "draft"]
        with patch("sys.argv", args), patch.object(ab, "read_vmstat_swap", return_value=(0, 0)), \
                patch.object(ab, "read_swap_used_kb", return_value=0), \
                patch.object(ab, "run", side_effect=[([1, 2], "842617", [[0.0]]),
                                                   ([1, 2], "84 26 17", [[0.0]])]) as run:
            with self.assertRaisesRegex(RuntimeError, "Dump"):
                ab.main()
            self.assertEqual(run.call_count, 2)

    def test_competing_dispatch_is_disabled(self):
        for axis in ("xxs_gu", "xxs_xor"):
            for flag in ("STRATA_GLIMMER_PF64_W2", "STRATA_GLIMMER_IQ3_NT_STAGGER"):
                self.assertEqual(arm_env({flag: "1"}, axis, 1)[flag], "0")
        flag = "STRATA_GLIMMER_SWA_WMMA_PREFILL"
        self.assertEqual(arm_env({flag: "1"}, "swa", 1)[flag], "0")

    def test_fused_axis(self):
        for arm in (0, 1):
            env = arm_env({"STRATA_GLIMMER_XXS_XOR": "1"}, "xxs_gu", arm)
            self.assertEqual(env["STRATA_GLIMMER_XXS_XOR"], "1")
            self.assertEqual(env["STRATA_GLIMMER_XXS_GU_XOR"], str(arm))

    def test_combined_axis_and_inventory(self):
        from glimmer_history_ab import CASES
        for arm in (0, 1):
            env = arm_env({}, "xxs_all", arm)
            self.assertEqual(env["STRATA_GLIMMER_XXS_XOR"], str(arm))
            self.assertEqual(env["STRATA_GLIMMER_XXS_GU_XOR"], str(arm))
        prompt, expected = CASES["inventory"]
        self.assertIn("Depot 5: 8 boxes", prompt)
        self.assertEqual(expected, str(8 * 6 - 5 + 2 - 6))

    def test_xxs_axis(self):
        for arm in (0, 1):
            env = arm_env({"STRATA_GLIMMER_IQ3S_PF128":"1"}, "xxs_xor", arm)
            self.assertEqual(env["STRATA_GLIMMER_IQ3S_PF128"], "1")
            self.assertEqual(env["STRATA_GLIMMER_XXS_XOR"], str(arm))

    def test_spacing_fails_long_needle(self):
        from unittest.mock import patch
        import glimmer_history_ab as ab
        args = ["runner", "--axis", "pf128", "--case", "middle8k",
                "--model", "model", "--dflash-model", "draft"]
        with patch("sys.argv", args), patch.object(ab, "read_vmstat_swap", return_value=(0, 0)), \
                patch.object(ab, "read_swap_used_kb", return_value=0), \
                patch.object(ab, "run", return_value=([1, 2], "84 26 17", 1.0)):
            with self.assertRaisesRegex(RuntimeError, "Needle"):
                ab.main()

    def test_transfer_codes(self):
        from glimmer_history_ab import CASES
        for case in ("zero8k", "repeat8k", "decoy8k"):
            prompt, answer = CASES[case]
            self.assertEqual(prompt.count(answer), 1)
            self.assertRegex(answer, r"^[0-9]{6}$")
            self.assertIn("971503", prompt)

    def test_long_probes(self):
        from glimmer_history_ab import CASES, case_command
        from types import SimpleNamespace
        args = SimpleNamespace(axis="prefill", binary="new", reference_binary="old", model="m", dflash_model="d")
        for case in ("early8k", "middle8k", "late8k"):
            args.case = case
            prompt, expected = CASES[case]
            self.assertEqual(prompt.count(expected), 1)
            self.assertEqual(prompt.count("The sky is blue."), 1630)
            a, b = (case_command(args, i) for i in (0, 1))
            self.assertEqual((a[0], b[0]), ("old", "new"))
            self.assertEqual(a[1:], b[1:])
            self.assertEqual(a[a.index("--ctx")+1], "8448")
            self.assertEqual(a[a.index("--max-tokens")+1], "24")

    def test_pf128_axis(self):
        for arm in (0, 1):
            env = arm_env({"STRATA_GLIMMER_HISTORY": "1"}, "pf128", arm)
            self.assertEqual(env["STRATA_GLIMMER_HISTORY"], "1")
            self.assertEqual(env["STRATA_GLIMMER_IQ3S_PF128"], str(arm))

    def test_swa_axis(self):
        source = {"STRATA_GLIMMER_HISTORY": "1", "STRATA_GLIMMER_SWA_FLASH2": "1"}
        a = arm_env(source, "swa", 0)
        b = arm_env(source, "swa", 1)
        self.assertEqual(a["STRATA_GLIMMER_HISTORY"], "1")
        self.assertEqual(a["STRATA_GLIMMER_SWA_FLASH2"], "0")
        self.assertEqual(a["STRATA_GLIMMER_SWA_PREFILL_SHARE"], "0")
        self.assertEqual(b["STRATA_GLIMMER_SWA_PREFILL_SHARE"], "1")
        self.assertEqual(a.keys(), b.keys())
        self.assertEqual(source["STRATA_GLIMMER_SWA_FLASH2"], "1")

    def test_residency_axis(self):
        env = arm_env({"STRATA_GLIMMER_DF2_PREFILL_OFFLOAD_MIN": "0"}, "residency", 1)
        self.assertNotIn("STRATA_GLIMMER_DF2_PREFILL_OFFLOAD_MIN", env)
        self.assertEqual(env["STRATA_GLIMMER_DF2_KEEP_IF_FITS"], "1")

    def test_preserve_whitespace(self):
        self.assertEqual(parse_answer("  Output :  a \n\n"), " a \n")

    def test_bad_kld(self):
        check_kld([0.0, 0.006])
        for v in (float("nan"), float("inf"), 0.0061):
            with self.assertRaises(RuntimeError):
                check_kld([0.0, v])

    def test_reject_and_stop(self):
        # Each tuple gives absolute position, verify width and committed count.
        self.assertEqual(committed_rows([(100, 8, 2), (102, 16, 7)], 5),
                         [0, 1, 8, 9, 10])

    def test_inconsistent_trace(self):
        for trace in ([(12, 8, 1), (14, 8, 3)], [(0, 16, 17)], [(8, 8, 0)], [(0, 8, 1)]):
            with self.assertRaises(ValueError):
                committed_rows(trace, 4)


if __name__ == "__main__":
    unittest.main()
