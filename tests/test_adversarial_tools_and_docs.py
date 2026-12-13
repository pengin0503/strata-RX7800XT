#!/usr/bin/env python3
"""Adversarial audit test suite for Track 1-4 Python tools, Bash wrappers, and agy docs."""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import sqlite3
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
DOCS_DIR = REPO_ROOT / "docs" / "agy"
HANDOFF_DOC = DOCS_DIR / "HARDWARE_FREE_TRACK1_4_HANDOFF_2026_12_10.md"
INDEX_JSON = DOCS_DIR / "HARDWARE_FREE_TRACK1_4_INDEX.json"

sys.path.insert(0, str(TOOLS_DIR))

import apply_track1_adversarial_hardening as hardening  # noqa: E402
import bilingual_needle_512k_suite as needle_suite  # noqa: E402
import gfx1101_shape_lut_autotuner as lut_tuner  # noqa: E402
import m9_ja_lora_6axis_eval as m9_eval  # noqa: E402
import rocpd_compact_summarizer as rocpd_sum  # noqa: E402
import track1_ab_evaluator as ab_eval  # noqa: E402


class TestDocsAndIndexIntegrity(unittest.TestCase):
    def test_index_json_parses_and_all_indexed_paths_exist(self) -> None:
        self.assertTrue(INDEX_JSON.is_file(), f"Missing {INDEX_JSON}")
        data = json.loads(INDEX_JSON.read_text(encoding="utf-8"))
        self.assertIsInstance(data, dict)

        handoff_rel = data.get("handoff_doc")
        self.assertTrue(handoff_rel)
        self.assertTrue((REPO_ROOT / handoff_rel).is_file(), f"Missing handoff_doc: {handoff_rel}")

        tracks = data.get("tracks", {})
        self.assertGreater(len(tracks), 0)
        checked = 0
        for track_name, track_info in tracks.items():
            for rel_path in track_info.get("files", []):
                with self.subTest(track=track_name, path=rel_path):
                    self.assertTrue(
                        (REPO_ROOT / rel_path).is_file(),
                        f"Indexed file missing on disk: {rel_path}",
                    )
                    checked += 1
        self.assertGreaterEqual(checked, 20)

    def test_handoff_doc_cli_commands_match_actual_cli_and_exit_zero(self) -> None:
        text = HANDOFF_DOC.read_text(encoding="utf-8")
        # Ensure the broken legacy LUT command is gone and the real subcommand is present
        self.assertNotIn("--template configs/gfx1101_mix1_shape_lut.template.json --dry-run", text)
        self.assertIn(
            "python3 tools/gfx1101_shape_lut_autotuner.py validate --lut configs/gfx1101_mix1_shape_lut.template.json",
            text,
        )
        # Ensure live Track 1 AB command includes --model
        self.assertIn(
            "bash tools/TRACK1-CUMULATIVE-KLD-AND-ZERO-CODE-AB.sh --model",
            text,
        )

        # Extract fenced bash code blocks from handoff doc
        blocks = re.findall(r"```bash\n(.*?)```", text, re.DOTALL)
        self.assertGreaterEqual(len(blocks), 5)

        commands_to_run: list[str] = []
        for block in blocks:
            # Join line continuations
            joined = block.replace("\\\n", " ")
            for line in joined.splitlines():
                cmd = line.strip()
                if not cmd or cmd.startswith("#"):
                    continue
                if "unittest discover" in cmd:
                    continue
                # Run documented --help and validate commands directly
                if "--help" in cmd or " validate " in cmd:
                    commands_to_run.append(cmd)
                # Verify live-HW commands work in --dry-run mode with the exact documented flags
                elif "VERIFY-ROCM102-OVERLAY-RUNPATH.sh" in cmd:
                    commands_to_run.append(cmd + " --dry-run")
                elif "RUN-WITH-GFX1101-COMPUTE-PROFILE.sh" in cmd:
                    commands_to_run.append(
                        "bash tools/RUN-WITH-GFX1101-COMPUTE-PROFILE.sh --dry-run --card card1 --cores 0-7 --nice -10 -- "
                        "bash tools/TRACK1-CUMULATIVE-KLD-AND-ZERO-CODE-AB.sh --dry-run"
                    )
                elif "RUN-ROCPROFV3-GFX1101-M10-M13.sh" in cmd:
                    commands_to_run.append(
                        "bash tools/RUN-ROCPROFV3-GFX1101-M10-M13.sh --dry-run --mode both --card card1 "
                        f"--out-dir {shlex.quote(str(Path(tempfile.gettempdir()) / 'test_adv_rocprof'))} -- echo bench"
                    )

        self.assertGreaterEqual(len(commands_to_run), 6)
        if os.name == "nt":
            self.skipTest("Linux bash wrapper checks skipped on Windows")
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")
        for cmd in commands_to_run:
            with self.subTest(cmd=cmd):
                sub_env = {k: v for k, v in os.environ.items() if k != "BASH_ENV"}
                res = subprocess.run(
                    [bash, "--norc", "--noprofile", "-c", f"cd {shlex.quote(str(REPO_ROOT))} && {cmd}"],
                    cwd=str(REPO_ROOT),
                    env=sub_env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )
                self.assertEqual(
                    res.returncode,
                    0,
                    f"Documented command failed ({res.returncode}): {cmd}\nstderr: {res.stderr}",
                )

    def test_all_tools_help_exits_zero(self) -> None:
        py_tools = [
            [sys.executable, str(TOOLS_DIR / "apply_track1_adversarial_hardening.py"), "--help"],
            [sys.executable, str(TOOLS_DIR / "track1_ab_evaluator.py"), "--help"],
            [sys.executable, str(TOOLS_DIR / "bilingual_needle_512k_suite.py"), "--help"],
            [sys.executable, str(TOOLS_DIR / "rocpd_compact_summarizer.py"), "--help"],
            [sys.executable, str(TOOLS_DIR / "m9_ja_lora_6axis_eval.py"), "--help"],
            [sys.executable, str(TOOLS_DIR / "gfx1101_shape_lut_autotuner.py"), "--help"],
        ]
        for argv in py_tools:
            with self.subTest(tool=Path(argv[1]).name):
                res = subprocess.run(argv, cwd=str(REPO_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
                self.assertEqual(res.returncode, 0, f"--help failed: {res.stderr}")
        if os.name == "nt":
            self.skipTest("Linux bash wrapper checks skipped on Windows")
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")
        sh_tools = [
            [bash, str(TOOLS_DIR / "TRACK1-CUMULATIVE-KLD-AND-ZERO-CODE-AB.sh"), "--help"],
            [bash, str(TOOLS_DIR / "RUN-WITH-GFX1101-COMPUTE-PROFILE.sh"), "--help"],
            [bash, str(TOOLS_DIR / "RUN-ROCPROFV3-GFX1101-M10-M13.sh"), "--help"],
            [bash, str(TOOLS_DIR / "VERIFY-ROCM102-OVERLAY-RUNPATH.sh"), "--help"],
        ]
        for argv in sh_tools:
            with self.subTest(tool=Path(argv[1]).name):
                res = subprocess.run(argv, cwd=str(REPO_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
                self.assertEqual(res.returncode, 0, f"--help failed: {res.stderr}")


class TestBashScriptsAdversarial(unittest.TestCase):
    def test_missing_option_values_exit_2_cleanly(self) -> None:
        if os.name == "nt":
            self.skipTest("Linux bash wrapper checks skipped on Windows")
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")
        cases = [
            [bash, str(TOOLS_DIR / "TRACK1-CUMULATIVE-KLD-AND-ZERO-CODE-AB.sh"), "--out-dir"],
            [bash, str(TOOLS_DIR / "TRACK1-CUMULATIVE-KLD-AND-ZERO-CODE-AB.sh"), "--model"],
            [bash, str(TOOLS_DIR / "TRACK1-CUMULATIVE-KLD-AND-ZERO-CODE-AB.sh"), "--sdma-values"],
            [bash, str(TOOLS_DIR / "RUN-WITH-GFX1101-COMPUTE-PROFILE.sh"), "--card"],
            [bash, str(TOOLS_DIR / "RUN-ROCPROFV3-GFX1101-M10-M13.sh"), "--tokens"],
            [bash, str(TOOLS_DIR / "VERIFY-ROCM102-OVERLAY-RUNPATH.sh"), "--binary"],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                res = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
                self.assertEqual(res.returncode, 2, f"Expected exit 2, got {res.returncode}: {res.stderr}")
                self.assertNotIn("unbound variable", res.stderr)

    def test_injection_and_traversal_args_rejected(self) -> None:
        if os.name == "nt":
            self.skipTest("Linux bash wrapper checks skipped on Windows")
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")
        bad_cases = [
            [bash, str(TOOLS_DIR / "RUN-WITH-GFX1101-COMPUTE-PROFILE.sh"), "--dry-run", "--card", "../../etc"],
            [bash, str(TOOLS_DIR / "RUN-WITH-GFX1101-COMPUTE-PROFILE.sh"), "--dry-run", "--card", "card1;id"],
            [bash, str(TOOLS_DIR / "RUN-WITH-GFX1101-COMPUTE-PROFILE.sh"), "--dry-run", "--cores", "0-7;id"],
            [bash, str(TOOLS_DIR / "RUN-WITH-GFX1101-COMPUTE-PROFILE.sh"), "--dry-run", "--nice", "abc"],
            [bash, str(TOOLS_DIR / "RUN-ROCPROFV3-GFX1101-M10-M13.sh"), "--dry-run", "--card", "../card0"],
            [bash, str(TOOLS_DIR / "RUN-ROCPROFV3-GFX1101-M10-M13.sh"), "--dry-run", "--tokens", "0"],
            [bash, str(TOOLS_DIR / "RUN-ROCPROFV3-GFX1101-M10-M13.sh"), "--dry-run", "--tokens", "-5"],
        ]
        for argv in bad_cases:
            with self.subTest(argv=argv):
                res = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
                self.assertEqual(res.returncode, 2, f"Expected exit 2 for {argv}, got {res.returncode}")

    def test_injection_like_filenames_safe_in_bash_scripts(self) -> None:
        if os.name == "nt":
            self.skipTest("Linux bash wrapper checks skipped on Windows")
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")
        weird_name = "/tmp/nonexistent $(echo PWNED) `echo PWNED` -flag"
        res = subprocess.run(
            [bash, str(TOOLS_DIR / "VERIFY-ROCM102-OVERLAY-RUNPATH.sh"), "--dry-run", "--binary", weird_name],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        self.assertEqual(res.returncode, 0)
        self.assertNotIn("PWNED\n", res.stdout)
        self.assertIn("$(echo PWNED)", res.stdout)

        # Leading dash binary path in live mode should report not found (exit 2), not option error
        res2 = subprocess.run(
            [bash, str(TOOLS_DIR / "VERIFY-ROCM102-OVERLAY-RUNPATH.sh"), "--binary", "-definitely-missing"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        self.assertEqual(res2.returncode, 2)

    def test_all_four_bash_scripts_never_modify_rocm_or_undervolt_and_have_traps(self) -> None:
        scripts = [
            TOOLS_DIR / "TRACK1-CUMULATIVE-KLD-AND-ZERO-CODE-AB.sh",
            TOOLS_DIR / "RUN-WITH-GFX1101-COMPUTE-PROFILE.sh",
            TOOLS_DIR / "RUN-ROCPROFV3-GFX1101-M10-M13.sh",
            TOOLS_DIR / "VERIFY-ROCM102-OVERLAY-RUNPATH.sh",
        ]
        trap_re = re.compile(r"^\s*trap\s+\S+\s+EXIT\s+INT\s+TERM\b", re.MULTILINE)
        for s in scripts:
            with self.subTest(script=s.name):
                txt = s.read_text(encoding="utf-8")
                self.assertRegex(txt, trap_re)
                self.assertNotRegex(txt, r"\b(rm|mv|cp|chmod|chown|tee|mkdir|ln)\b[^\n]*/opt/rocm")
                self.assertNotRegex(txt, r">\s*[^\n]*pp_od_clk_voltage")


class TestPythonToolsAdversarial(unittest.TestCase):
    def test_rocpd_empty_sqlite_and_empty_tables_and_corrupt_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1. Completely empty SQLite DB (0 tables)
            empty_db = Path(td) / "empty.db"
            sqlite3.connect(str(empty_db)).close()
            out_json = rocpd_sum.summarize_rocpd_json(empty_db)
            parsed = json.loads(out_json)
            self.assertTrue(parsed["zero_read_trap"])
            self.assertEqual(parsed["top3_kernels"], [])
            self.assertLessEqual(len(out_json), rocpd_sum.MAX_JSON_CHARS)

            # 2. Empty tables + NULL IDs
            null_db = Path(td) / "nulls.db"
            conn = sqlite3.connect(str(null_db))
            conn.execute("CREATE TABLE rocpd_string (id INTEGER, string TEXT)")
            conn.execute("INSERT INTO rocpd_string VALUES (NULL, 'bad')")
            conn.execute("CREATE TABLE rocpd_kernel_dispatch (kernel_id INTEGER, start INTEGER, end INTEGER)")
            conn.execute("CREATE TABLE rocpd_pmc_event (counter_id INTEGER, counter_value REAL)")
            conn.execute("INSERT INTO rocpd_pmc_event VALUES (NULL, 10.0)")
            conn.commit()
            conn.close()
            out_json2 = rocpd_sum.summarize_rocpd_json(null_db)
            self.assertLessEqual(len(out_json2), rocpd_sum.MAX_JSON_CHARS)

            # 3. tokens=0 and tokens=-1 raise ValueError
            with self.assertRaises(ValueError):
                rocpd_sum.summarize_rocpd(empty_db, tokens=0)
            with self.assertRaises(ValueError):
                rocpd_sum.summarize_rocpd(empty_db, tokens=-3)

            # 4. CSV with NaN/Inf and huge mangled kernel names
            bad_csv = Path(td) / "nan_huge.csv"
            huge_name = "void_mangled_" + ("X" * 3000)
            bad_csv.write_text(
                "kernel_name,start_ns,end_ns,GL2C_HIT,GL2C_MISS,FETCH_SIZE,WRITE_SIZE\n"
                f"{huge_name}_1,0,1000000,NaN,Inf,-Inf,128\n"
                f"{huge_name}_2,1000000,2000000,10,5,NaN,Inf\n"
                f"{huge_name}_3,2000000,3000000,20,5,64,64\n",
                encoding="utf-8",
            )
            csv_json = rocpd_sum.summarize_rocpd_json(bad_csv)
            self.assertLessEqual(len(csv_json), rocpd_sum.MAX_JSON_CHARS)
            csv_parsed = json.loads(csv_json)
            self.assertTrue(math.isfinite(csv_parsed["metrics"]["L2_hit_rate_pct"]))
            self.assertTrue(math.isfinite(csv_parsed["metrics"]["effective_bw_gbs"]))

            # 5. Corrupt non-SQLite file via CLI exits cleanly with 2
            corrupt = Path(td) / "corrupt.db"
            corrupt.write_bytes(b"NOT A SQLITE FILE \x00\xff\xfe")
            res = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "rocpd_compact_summarizer.py"), str(corrupt)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(res.returncode, 2)
            self.assertIn("Error:", res.stderr)

    def test_m9_missing_responses_nan_inf_corrupt_json_and_budget(self) -> None:
        # Missing all responses + None values + NaN/Inf/negative tok_s
        for bad_tok in (float("nan"), float("inf"), float("-inf"), -10.0):
            with self.subTest(tok_s=bad_tok):
                out_json = m9_eval.evaluate_m9_lora_json(
                    {"ja_01": None},
                    throughput_tok_s=bad_tok,
                    adapters=["A" * 5000],
                )
                self.assertLessEqual(len(out_json), m9_eval.MAX_JSON_CHARS)
                parsed = json.loads(out_json)
                self.assertEqual(parsed["verdict"], m9_eval.VERDICT_FALLBACK)
                self.assertEqual(parsed["prompts_evaluated"], 0)
                self.assertIn("invalid_tok_s", parsed["fail_reasons"])
                self.assertIsNone(parsed["metrics"]["throughput_tok_s"])

        # Corrupt JSON via CLI exits 2 cleanly
        with tempfile.TemporaryDirectory() as td:
            bad_json = Path(td) / "corrupt.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            res = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "m9_ja_lora_6axis_eval.py"), "--responses", str(bad_json)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(res.returncode, 2)
            self.assertIn("Error:", res.stderr)

    def test_track1_ab_evaluator_nan_inf_negative_corrupt_and_valid_json_budget(self) -> None:
        bad_record = {
            "arm": "adversarial_arm",
            "reference": "not_a_dict",
            "env": ["not_a_dict"],
            "vmstat": None,
            "delta_kld": float("nan"),
            "tok_per_s": float("inf"),
            "avg_power_w": -50.0,
            "needle_256k_q4_0": {"context_len": "bad", "kv_type": "q4_0", "passed": True, "total": 3},
        }
        res = ab_eval.evaluate_record(bad_record)
        compact = ab_eval.format_compact_json(res)
        self.assertLessEqual(len(compact), ab_eval.MAX_COMPACT_JSON_CHARS)
        parsed = json.loads(compact)
        self.assertIn(parsed["verdict"], ab_eval.VALID_VERDICTS)
        self.assertIsNone(parsed["metrics"]["delta_kld"])
        self.assertIsNone(parsed["metrics"]["tok_s"])
        self.assertIsNone(parsed["metrics"]["avg_w"])

        # Tight max_chars must still return valid JSON, never truncated mid-object
        huge_payload = {
            "schema": ab_eval.SCHEMA_NAME,
            "schema_version": ab_eval.SCHEMA_VERSION,
            "track": "track1",
            "verdict": "REJECT",
            "reasons": ["R" * 500 for _ in range(10)],
            "arms": [{"arm": f"arm_{i}_" + "A" * 100, "verdict": "REJECT"} for i in range(20)],
        }
        tight = ab_eval.format_compact_json(huge_payload, max_chars=120)
        self.assertLessEqual(len(tight), 120)
        self.assertIsInstance(json.loads(tight), dict)

        # Corrupt JSON via CLI exits 2 cleanly
        with tempfile.TemporaryDirectory() as td:
            corrupt = Path(td) / "corrupt.json"
            corrupt.write_text("{corrupt", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "track1_ab_evaluator.py"), "--input", str(corrupt)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(proc.returncode, 2)

    def test_hardening_multiline_cpp_nested_parens_and_comments(self) -> None:
        # Multi-line if with nested parens and a commented-out decoy
        src = (
            "#include <hip/hip_runtime.h>\n"
            "void dispatch(int N, int K) {\n"
            "    // if (N == 4) mix_bf16_gemm_n4_kernel();\n"
            "    if (\n"
            "        N == 4 &&\n"
            "        is_aligned(K)\n"
            "    ) {\n"
            "        mix_bf16_gemm_n4_kernel<<<1, 1>>>();\n"
            "    }\n"
            "}\n"
        )
        patched, changed, _ = hardening.patch_mix_mad1_n4_guard(src)
        self.assertTrue(changed)
        # Commented-out line must remain untouched; real if must have balanced parens
        self.assertIn("// if (N == 4) mix_bf16_gemm_n4_kernel();", patched)
        self.assertIn("N == 4 && strata_mix_n4_opt_in_enabled() &&", patched)
        self.assertEqual(patched.count("("), patched.count(")"))
        # Idempotent
        patched2, changed2, _ = hardening.patch_mix_mad1_n4_guard(patched)
        self.assertFalse(changed2)
        self.assertEqual(patched2, patched)

        # CMake with commented-out flags must NOT pass verify_build_flags
        cmake_commented = (
            "cmake_minimum_required(VERSION 3.24)\n"
            "project(\n"
            "  strata\n"
            "  LANGUAGES CXX\n"
            ")\n"
            "# add_compile_options(-march=znver5)\n"
            "# add_link_options(-Wl,--enable-new-dtags)\n"
        )
        st = hardening.verify_build_flags(cmake_commented)
        self.assertFalse(st["ok"])
        patched_cm, cm_changed, _ = hardening.patch_build_flags_text(cmake_commented, "CMakeLists.txt")
        self.assertTrue(cm_changed)
        self.assertTrue(hardening.verify_build_flags(patched_cm)["ok"])

        # Commented-out prefill_chunk = 128; must NOT be matched
        avalon_commented = "// prefill_chunk = 128;\nint main() { return 0; }\n"
        _, av_changed, av_details = hardening.patch_mix_main_avalon_guard(avalon_commented)
        self.assertFalse(av_changed)
        self.assertTrue(av_details.startswith("anchor missing"))

    def test_lut_autotuner_bool_nan_and_corrupt_defaults(self) -> None:
        bad_lut = {
            "schema_version": "1.0.0",
            "arch": "gfx1101",
            "cu_count": 60,
            "rocm_version": "10.2",
            "model_signature": "test",
            "shapes": [
                {
                    "shape_id": "s1",
                    "op_name": "op",
                    "kernel_family": "MIX1",
                    "n": True,  # bool should be rejected!
                    "k": 1024,
                    "launch": {"nwarps": 4, "rows_per_block": True, "split_k": 1},
                }
            ],
        }
        ok, errs = lut_tuner.validate_lut_data(bad_lut)
        self.assertFalse(ok)
        self.assertGreaterEqual(len(errs), 2)

        with tempfile.TemporaryDirectory() as td:
            corrupt_def = Path(td) / "corrupt_def.json"
            valid_tpl = json.loads((REPO_ROOT / "configs" / "gfx1101_mix1_shape_lut.template.json").read_text(encoding="utf-8"))
            valid_tpl["defaults"]["nwarps"] = "not_an_int"
            corrupt_def.write_text(json.dumps(valid_tpl), encoding="utf-8")
            res = lut_tuner.load_runtime_lut(corrupt_def)
            self.assertFalse(res.loaded)
            self.assertTrue(res.used_fallback)

        with self.assertRaises(ValueError):
            lut_tuner.plan_mix_s_budget("ubuntu_2404_display", vram_core_gib=float("nan"))
        with self.assertRaises(ValueError):
            lut_tuner.plan_qwen4_flash_budget("ubuntu_2404_display", total_model_gib=-5.0)
        with self.assertRaises(ValueError):
            lut_tuner.plan_dense_27b_budget("ubuntu_2404_display", weights_gib=float("inf"))

    def test_bilingual_needle_missing_verify_file_exits_cleanly(self) -> None:
        res = subprocess.run(
            [
                sys.executable,
                str(TOOLS_DIR / "bilingual_needle_512k_suite.py"),
                "--smoke",
                "--verify-file",
                str(Path(tempfile.gettempdir()) / "does_not_exist_needle_verify_file.txt"),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("Error:", res.stderr)


if __name__ == "__main__":
    unittest.main()
