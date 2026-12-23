"""Exercise the real quality-gate CLI with a weight-free child process."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "tools/rx7800xt_glimmer_i8_quality_gate.py"
W12 = ("STRATA_GLIMMER_SWA_WMMA_PREFILL", "STRATA_GLIMMER_GLOBAL_Q8_WMMA")
FAKE = """#!/usr/bin/env python3
import json, os, re, struct, sys
from pathlib import Path
args = sys.argv[1:]
prompt = args[args.index('--prompt')+1]
n = int(args[args.index('--max-tokens')+1])
with open(os.environ['RECEIPTS'], 'a') as f:
    f.write(json.dumps({'argv':args, 'env':{k:v for k,v in os.environ.items() if k.startswith('STRATA_')}})+'\\n')
dump = os.environ.get('STRATA_GLIMMER_DUMP_LOGITS_PATH')
if dump:
    Path(dump).write_bytes(struct.pack('<ii6f', 6, 1, 5, 4, 3, 2, 1, 0))
print('  Prefill: 123 tok in 400 ms (307.50 tok/s)')
if os.environ.get('FAKE_MODE') != 'missing_speed':
    print(f'  Decode : {n} tok in 1000.0 ms (100.00 tok/s, 10.00 ms/tok)')
m = re.search(r'(?:ALPHA|DELTA|OMEGA)-[0-9]+-[A-Z0-9]+', prompt)
if m and os.environ.get('FAKE_MODE') == 'echo':
    print(prompt, file=sys.stderr)
    print('  Output : WRONG')
elif m:
    print('  Output : '+m.group(0))
else:
    print('  Output : example')
"""

class LiveGateTest(unittest.TestCase):
    def run_gate(self, mode="", dry=False, profile="s11p41", extras=True):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            child = p / "fake"
            child.write_text(FAKE)
            child.chmod(0o755)
            env = dict(os.environ, RECEIPTS=str(p/"receipts"), FAKE_MODE=mode,
                       STRATA_GLIMMER_SWA_WMMA_PREFILL="1",
                       STRATA_GLIMMER_GLOBAL_Q8_WMMA="1",
                       STRATA_GLIMMER_IQ3_I8_WMMA="1",
                       STRATA_GLIMMER_SWA_PREFILL_SHARE="0")
            cmd = [sys.executable, str(GATE), "--binary", str(child), "--model", "model.gguf",
                   "--dflash-model", "draft.gguf", "--repeats", "1", "--out-dir", str(p/"out"),
                   "--profile", profile]
            if extras:
                for flag in W12:
                    cmd.extend(["--extra-env", flag+"=1"])
            if dry:
                cmd.append("--dry-run")
            result = subprocess.run(cmd, env=env, text=True, capture_output=True)
            report_path = p/"out"/"glimmer_i8_gate_report.json"
            report = json.loads(report_path.read_text()) if report_path.exists() else None
            receipts = [json.loads(line) for line in (p/"receipts").read_text().splitlines()] if (p/"receipts").exists() else []
            return result, report, receipts

    def test_live_children_match_dry_run(self):
        plan, _, _ = self.run_gate(dry=True)
        pairs = json.loads(plan.stdout)["profile_envs"]["s11p41"]
        result, report, receipts = self.run_gate()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(receipts), 15)
        for rec in receipts:
            env = rec["env"]
            arm = "candidate_env" if env["STRATA_GLIMMER_IQ3_I8_WMMA"] == "1" else "baseline_env"
            for key, val in pairs[arm].items():
                self.assertEqual(env.get(key), val, (arm, key))
        self.assertEqual(report["speed"][0]["tok_s_median"], 100.0)
        self.assertEqual(report["verdict"], "PASS_SCREENING_ONLY")

    def test_w12_isolates_only_two_flags(self):
        result, report, receipts = self.run_gate(profile="w12", extras=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(report["verdict"], "PASS_SCREENING_ONLY")
        self.assertEqual(len(receipts), 15)
        self.assertEqual(len([r for r in receipts if r["env"][W12[0]] == "0"]), 6)
        for rec in receipts:
            env = rec["env"]
            self.assertEqual(env[W12[0]], env[W12[1]])
            self.assertEqual(env["STRATA_GLIMMER_IQ3_I8_WMMA"], "1")
            self.assertEqual(env["STRATA_GLIMMER_SWA_PREFILL_SHARE"], "0")
        for i in range(0, 8, 2):
            self.assertEqual(receipts[i]["argv"], receipts[i+1]["argv"])

    def test_one_repeat_does_not_authorize_default_promotion(self):
        result, report, _ = self.run_gate(extras=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(report["verdict"], "PASS_SCREENING_ONLY")

    def test_all_cannot_silently_execute_a_single_pair(self):
        result, report, receipts = self.run_gate(profile="all", extras=False)
        self.assertEqual(result.returncode, 2)
        self.assertIsNone(report)
        self.assertEqual(receipts, [])


    def test_missing_decode_cannot_pass(self):
        result, report, _ = self.run_gate(mode="missing_speed")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotEqual(report["verdict"], "PASS_DEFAULT_ON_READY")

    def test_stderr_prompt_echo_cannot_pass_needle(self):
        result, report, _ = self.run_gate(mode="echo")
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(all(not n["found"] for n in report["needle"]))

if __name__ == "__main__":
    unittest.main()
