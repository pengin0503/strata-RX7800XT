"""Unit tests for tools/ubuntu_rocm102_ab_judge.py and UBUNTU-ROCM102-AB-MATRIX-RUNNER.sh."""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import ubuntu_rocm102_ab_judge as judge  # noqa: E402


class TestUbuntuRocm102AbJudge(unittest.TestCase):
    def test_adoption_requires_matched_work_and_no_hidden_slowdown(self):
        base = dict(case="baseline", decode_tok_s=100, prefill_tok_s=2000, decode_ms_per_token=10,
                    peak_ram_mib=12000, peak_vram_mib=14500, stable=True, delta_kld=0, needle_pass="3/3",
                    pswpin_delta=0, pswpout_delta=0, pgmajfault_delta=0, model="same", ids_file="ja",
                    flags={}, prefill_tokens=256, decode_steps=256)
        for case in ("candidate", "kernarg_scratch"):
            cand = dict(base, case=case, decode_tok_s=104, decode_ms_per_token=1000 / 104)
            def verdict(**change):
                return judge.judge_records([base, dict(cand, **change)])[-1].verdict
            self.assertEqual(verdict(), "ADOPT")
            for change in (dict(decode_steps=3), dict(model="other"), dict(prefill_tokens=255),
                           dict(ids_file="code"), dict(flags={"chunk": 123}), dict(decode_ms_per_token=20)):
                with self.subTest(case=case, change=change):
                    self.assertEqual(verdict(**change), "UNMEASURED")
            self.assertNotEqual(verdict(decode_tok_s=50, decode_ms_per_token=20, prefill_tok_s=2040), "ADOPT")
            self.assertNotEqual(verdict(prefill_tok_s=1000), "ADOPT")
            self.assertNotEqual(verdict(decode_tok_s=100.996, decode_ms_per_token=1000 / 100.996), "ADOPT")
            for key in ("model", "ids_file", "flags", "prefill_tokens", "decode_steps"):
                stripped = [{k: v for k, v in r.items() if k != key} for r in (base, cand)]
                self.assertEqual(judge.judge_records(stripped)[1].verdict, "UNMEASURED", key)

    def test_adopts_speedup_and_rejects_0ssd_kld_needle_and_power_regressions(self) -> None:
        records = [
            {
                "case": "baseline",
                "decode_tok_s": 100.0,
                "prefill_tok_s": 2000.0,
                "avg_power_w": 200.0,
                "delta_kld": 0.0,
                "needle_pass": "3/3",
                "pswpin_delta": 0,
                "pswpout_delta": 0,
                "pgmajfault_delta": 0,
            },
            {
                "case": "kernarg_scratch",
                "decode_tok_s": 104.0,
                "prefill_tok_s": 2100.0,
                "avg_power_w": 202.0,
                "delta_kld": 0.0001,
                "needle_pass": "3/3",
                "pswpin_delta": 0,
                "pswpout_delta": 0,
                "pgmajfault_delta": 0,
            },
            {
                "case": "interrupt_off",
                "decode_tok_s": 100.5,
                "prefill_tok_s": 2010.0,
                "avg_power_w": 220.0,
                "delta_kld": 0.0,
                "needle_pass": "3/3",
                "pswpin_delta": 0,
                "pswpout_delta": 0,
                "pgmajfault_delta": 0,
            },
            {
                "case": "bad_swap",
                "decode_tok_s": 110.0,
                "prefill_tok_s": 2200.0,
                "avg_power_w": 200.0,
                "delta_kld": 0.0,
                "needle_pass": "3/3",
                "pswpin_delta": 1,
                "pswpout_delta": 0,
                "pgmajfault_delta": 0,
            },
            {
                "case": "bad_kld",
                "decode_tok_s": 112.0,
                "prefill_tok_s": 2300.0,
                "avg_power_w": 200.0,
                "delta_kld": 0.008,
                "needle_pass": "3/3",
                "pswpin_delta": 0,
                "pswpout_delta": 0,
                "pgmajfault_delta": 0,
            },
            {
                "case": "bad_needle",
                "decode_tok_s": 112.0,
                "prefill_tok_s": 2300.0,
                "avg_power_w": 200.0,
                "delta_kld": 0.001,
                "needle_pass": "2/3",
                "pswpin_delta": 0,
                "pswpout_delta": 0,
                "pgmajfault_delta": 0,
            },
        ]

        for rec in records:
            rec.update(stable=True, peak_ram_mib=12000, peak_vram_mib=14500,
                       decode_ms_per_token=1000 / rec["decode_tok_s"], model="same", ids_file="ja",
                       flags={}, prefill_tokens=256, decode_steps=256)
        res = {j.case: j for j in judge.judge_records(records)}
        self.assertEqual(res["baseline"].verdict, "BASELINE")
        self.assertEqual(res["kernarg_scratch"].verdict, "ADOPT")
        self.assertEqual(res["interrupt_off"].verdict, "REJECT")
        self.assertTrue(any("POWER_REGRESSION" in r for r in res["interrupt_off"].reasons))
        self.assertEqual(res["bad_swap"].verdict, "REJECT")
        self.assertTrue(any("0-SSD_VIOLATION" in r for r in res["bad_swap"].reasons))
        self.assertEqual(res["bad_kld"].verdict, "REJECT")
        self.assertEqual(res["bad_needle"].verdict, "REJECT")

    def test_cli_json_and_markdown_output(self) -> None:
        script = REPO_ROOT / "tools" / "ubuntu_rocm102_ab_judge.py"
        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl = pathlib.Path(tmpdir) / "summary.jsonl"
            jsonl.write_text(
                "\n".join(
                    [
                        json.dumps({"case": "baseline", "decode_tok_s": 100.0, "avg_power_w": 200.0}),
                        json.dumps({"case": "zen5_pcores_ple_ram", "decode_tok_s": 103.5, "avg_power_w": 201.0}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            r_json = subprocess.run(
                [sys.executable, str(script), str(jsonl), "--json"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(r_json.returncode, 3, r_json.stderr)
            parsed = json.loads(r_json.stdout)
            self.assertEqual(parsed[1]["verdict"], "UNMEASURED")
            self.assertFalse(parsed[1]["quality_ok"])
            self.assertFalse(parsed[1]["zero_ssd_ok"])

            r_md = subprocess.run(
                [sys.executable, str(script), str(jsonl)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(r_md.returncode, 3, r_md.stderr)
            self.assertIn("| `zen5_pcores_ple_ram` | **UNMEASURED** |", r_md.stdout)

    def test_missing_evidence_either_order_never_adopts(self) -> None:
        base = dict(case="baseline", decode_tok_s=40, prefill_tok_s=600, decode_ms_per_token=25,
                    peak_ram_mib=8192, peak_vram_mib=14200, stable=True, delta_kld=0, needle_pass="3/3",
                    pswpin_delta=0, pswpout_delta=0, pgmajfault_delta=0, model="same", ids_file="ja",
                    flags={}, prefill_tokens=256, decode_steps=256)
        cand = dict(base, case="candidate", decode_tok_s=45, decode_ms_per_token=1000 / 45)
        self.assertEqual(judge.judge_records([cand, base])[0].verdict, "ADOPT")
        for change in (dict(delta_kld=float("nan")), dict(delta_kld=-1), dict(cumulative_delta_kld=-1),
                       dict(needle_pass=None), dict(pswpout_delta=False),
                       dict(pgmajfault_delta=0.1), dict(peak_ram_mib=0), dict(stable=None),
                       dict(prefill_tok_s=float("inf")), dict(zero_ssd_ok="unknown")):
            for pair in ([dict(cand, **change), base], [cand, dict(base, **change)]):
                self.assertEqual(judge.judge_records(pair)[0].verdict, "UNMEASURED", change)
        self.assertEqual(judge.judge_records([dict(cand, model="other"), base])[0].verdict, "UNMEASURED")
        self.assertEqual(judge.judge_records([dict(cand, cumulative_delta_kld=0.007), base])[0].verdict, "REJECT")
        self.assertEqual(judge.judge_records([cand])[0].verdict, "UNMEASURED")
        self.assertEqual(judge.judge_records([cand, base, base])[0].verdict, "UNMEASURED")
        self.assertEqual(judge.judge_records([base, dict(cand, stable=False)])[1].verdict, "REJECT")

    def test_pair_runs_same_input_and_parses_mix_summary(self) -> None:
        if not shutil.which("bash") or not pathlib.Path("/proc/vmstat").is_file():
            self.skipTest("Linux only")
        log = ("--- METRICS ---\nPrefill : 512 toks in 800.0 ms (1.56 ms/tok, 640.0 tok/s)\n"
               "Decode  : 65 toks (64 steps) in 1600.0 ms (25.00 ms/tok, 40.00 tok/s)\n")
        self.assertEqual(judge.parse_mix_metrics("empty"), {})
        self.assertNotIn("decode_tok_s", judge.parse_mix_metrics(log.replace("65 toks", "1 toks")))
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for name in ("reference", "new build"):
                binary = root / name
                binary.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$0.args\"\ncat <<'LOG'\n" + log + "LOG\n")
                binary.chmod(0o700)
            command = ["bash", str(REPO_ROOT / "tools/UBUNTU-ROCM102-AB-MATRIX-RUNNER.sh"),
                       "--baseline-bin", str(root / "reference"), "--bin", str(root / "new build"),
                       "--candidate-first", "--out-dir", tmp, "--ids-file", "prompt ids.csv",
                       "--model", "same model.mix", "--execute"]
            subprocess.run(command, check=True, capture_output=True)
            rows = judge.load_jsonl(root / "summary.jsonl")
            self.assertEqual([r["case"] for r in rows], ["candidate", "baseline"])
            self.assertEqual((root / "reference.args").read_text(), (root / "new build.args").read_text())
            for row in rows:
                self.assertEqual(row["decode_steps"], 64)
                self.assertEqual(row["decode_tok_s"], 40)
                self.assertEqual(row["prefill_tok_s"], 640)
                self.assertEqual(row["decode_ms_per_token"], 25)
                self.assertNotIn("delta_kld", row)
            self.assertNotIn("ADOPT", [r.verdict for r in judge.judge_records(rows)])
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)

    def test_ubuntu_rocm102_ab_matrix_runner_dry_run(self) -> None:
        ab_runner = REPO_ROOT / "tools" / "UBUNTU-ROCM102-AB-MATRIX-RUNNER.sh"
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")

        syn = subprocess.run(
            [bash, "-n", str(ab_runner)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(syn.returncode, 0, syn.stderr)

        run = subprocess.run(
            [bash, str(ab_runner), "--dry-run"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        for expected in (
            "HIP_FORCE_DEV_KERNARG=1",
            "HSA_NO_SCRATCH_RECLAIM=1",
            "HSA_ENABLE_SDMA=0",
            "HSA_ENABLE_INTERRUPT=0",
            "taskset -c 0-7",
            "zen5_pcores_ple_ram",
            "LD_LIBRARY_PATH=",
        ):
            self.assertIn(expected, run.stdout)


if __name__ == "__main__":
    unittest.main()
