"""Native Swift long suite: synthetic GGUF headers and a real child, no GPU."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import bench_swift_long as suite
from tools import test_bench_swift_q4lite as fixtures

# Native stdout and STRATA_SPEC_TRACE. Quality windows are single rows;
# three-row timed bursts cross 1K boundaries and over-accept at max-new.
ENGINE = r'''#!/usr/bin/env python3
import os, struct, sys
from pathlib import Path

def arg(flag):
    return sys.argv[sys.argv.index(flag) + 1]

prompt = Path(arg('--tokens-file')).read_text().replace(',', ' ').split()
n = int(arg('--max-new'))
quality = os.environ.get('STRATA_LOGITS_DUMP')
trace = os.environ.get('STRATA_SPEC_TRACE')
assert '--stop-eos' in sys.argv and '--greedy' in sys.argv
assert int(arg('--max-context')) >= len(prompt) + n
assert not (trace and quality)
print('strata generate: native pack:', arg('--pack'), 'experts (largest blob 0.12 MB), token embedding Q6_K in VRAM (500 MiB, 0.1 s)', file=sys.stderr)
print('strata generate: PLE on, table 4 rows of', arg('--ple-gguf'), file=sys.stderr)
print('strata mtp: draft head over 95324 tokens (1.1 MiB)', file=sys.stderr)
if quality:
    assert n == 8
    with open(quality, 'wb') as stream:
        for i in range(n):
            stream.write(struct.pack('<4iq', 0x53474F4C, 1, 248320, i, len(prompt) - 1 + i))
            stream.write(bytes(248320 * 4))
treatment = os.environ['STRATA_VERIFY_FUSED_GUARD'] == '1'
rounds, drafts, emitted = 1, 0, 1
ms = 2 if treatment and prompt[0] == '1' else 1
lines = []
while emitted < n:
    width = 1 if quality else min(3, n - emitted + 1)
    emitted += width
    drafts += width - 1
    rounds += 1
    duration = 0.004 if treatment and trace and emitted > 1024 else 0.003
    ms += duration
    lines.append(f'{width} {width-1} 0 {duration:.3f} 0.8 0.5 0.0 0.0\n')
if trace:
    Path(trace).write_text(''.join(lines))
print('prompt  :', *prompt)
print('output  :', *(str(i % 23) for i in range(n)))
ratio = 1.0 if drafts else 0.0
print(f'speculation  {rounds} rounds of 5, drafts accepted {drafts} of {drafts} ({ratio:.3f}), {emitted/rounds:.2f} tokens per round')
print('resident RAM  1 GiB, 0 blob reads from the file')
print('expert tiers  decode: RAM 2 blobs, files 0 blobs, 0.0 MB read from the files')
print('prefill expert file bytes: 0')
print(f'decode  {n} tokens in {ms:.1f} ms  ->  {n*1000/ms:.2f} tok/s')
print(f'prefill  {len(prompt)-1} tokens in 1.0 ms  ->  {(len(prompt)-1)*1000}.00 tok/s  (time to first token 1.6 ms)')
'''


class SwiftLong(fixtures.SwiftFiles):
    def setUp(self):
        super().setUp()
        p = self.paths
        p["binary"].write_text(ENGINE)
        p["ja"] = p.pop("tokens")
        p["code"] = p["ja"].with_name("code.ids")
        p["code"].write_text("3 2 1")
        p["long"] = p["ja"].with_name("long.ids")
        p["long"].write_text("2 " * 32763 + "248045 74455 198 248068 198")
        p["vocab"].write_bytes(struct.pack("<95324i", *range(95324)))
        # Give the tiny fixture Qwen4's output shape. No real weights.
        native = p["native"]
        data = bytearray(native.read_bytes())
        struct.pack_into("<Q", data, data.index(b"output.weight") + len(b"output.weight") + 12, 248320)
        native.write_bytes(data)
        index = p["pack"] / "index.txt"
        index.write_text(index.read_text().replace(" 1024 4 ", " 1024 248320 "))
        for name in ("experts.bin.src.json", "conversions.json"):
            path = p["pack"] / name
            obj = json.loads(path.read_text())
            obj["source_sha256"] = [hashlib.sha256(data).hexdigest()]
            if "index_sha256" in obj:
                obj["index_sha256"] = hashlib.sha256(index.read_bytes()).hexdigest()
            path.write_text(json.dumps(obj))
        self.args = [arg for k, v in p.items() for arg in ("--" + k, str(v))]
        self.args += ["--arm", "guard"]

    def binary_pair(self):
        a = self.paths["binary"]
        b = a.with_name("candidate strata")
        for binary, treatment in ((a, False), (b, True)):
            binary.write_text(ENGINE.replace(
                "treatment = os.environ['STRATA_VERIFY_FUSED_GUARD'] == '1'",
                "assert 'STRATA_VERIFY_FUSED_GUARD' not in os.environ\n"
                "assert os.environ['STRATA_HC_Q8'] == os.environ['STRATA_KV_FP8'] == '0'\n"
                f"treatment = {treatment}"))
            binary.chmod(0o700)
        return a, b, self.args[:-2] + ["--candidate-binary", str(b)]

    def test_binary_mode_rejects_aliases_and_mixed_contrasts_before_launch(self):
        a, b, args = self.binary_pair()
        with patch.object(suite.bench.subprocess, "run", side_effect=AssertionError("launched")):
            with self.assertRaises(SystemExit):
                suite.main(args + ["--arm", "guard"])
            hidden_mix = b.with_name("strata-mix")
            b.rename(hidden_mix)
            b.symlink_to(hidden_mix)
            self.assertEqual(suite.main(args), 1)
            b.unlink()
            b.write_bytes(hidden_mix.read_bytes())
            self.assertEqual(suite.main(args), 1)  # non-executable candidate
            b.chmod(0o700)
            b.write_bytes(a.read_bytes())
            for path in (a, b):
                with self.subTest(path=path):
                    self.assertEqual(suite.main(args[:-1] + [str(path)]), 1)
            self.assertFalse(self.paths["out"].exists())

    def test_binary_suite_launches_distinct_executables_under_identical_conditions(self):
        a, b, args = self.binary_pair()
        p = self.paths
        # At the ordinary report's hashing cutoff, the binary contrast still
        # pins all MTP bytes. The fixture is a sparse file.
        with (p["mtp"] / "experts.bin").open("r+b") as f:
            f.truncate(128 << 20)
        preview = subprocess.run([sys.executable, "-B", suite.__file__, *args, "--dry-run"],
                                 capture_output=True, check=True)
        plan = p["out"].with_name("preview.json")
        plan.write_bytes(preview.stdout)
        self.assertFalse(p["out"].exists())
        expected = {side: hashlib.sha256(path.read_bytes()).hexdigest()
                    for side, path in (("A", a), ("B", b))}
        with patch.dict(os.environ, {"STRATA_VERIFY_FUSED_GUARD": "1"}), \
                patch.object(suite.bench, "swap", return_value=(0, 0, 0)), \
                patch.object(suite.bench, "swap_used_kib", return_value=0), \
                patch.object(suite.bench, "sha", wraps=suite.bench.sha) as sha:
            self.assertEqual(suite.main(args + ["--require-plan", str(plan)]), 0, self.stderr.getvalue())
        result = json.loads((p["out"] / "suite.json").read_text())
        self.assertEqual(result["verified_dry_run_sha256"], hashlib.sha256(preview.stdout).hexdigest())
        self.assertEqual(result["arm"], "binary")
        self.assertEqual(result["binary_sha256_by_side"], expected)
        self.assertEqual(result["env"]["A"], result["env"]["B"])
        self.assertFalse(result["adoption"])
        self.assertFalse(result["launch_scope"]["storage_cold_measured"])
        self.assertFalse(result["launch_scope"]["warm_process_measured"])
        self.assertIn("ja.decode_ms", result["screen"]["untraced_regressions"])
        self.assertIn("long_8192@8192", result["screen"]["trace_slowdowns"])
        for path in (a, b, p["native"], p["ple"], p["mtp"] / "experts.bin",
                     p["profile"], p["vocab"], p["pack"] / "experts.bin", p["ja"], p["code"], p["long"]):
            self.assertEqual(sum(call.args[0] == path for call in sha.call_args_list), 1)
            self.assertEqual(result["input_sha256"][str(path)], suite.bench.sha(path))
        for item in result["plan"]:
            first, second = (item["commands"][side] for side in "AB")
            self.assertEqual((first[0], second[0]), (str(a), str(b)))
            self.assertEqual(first[1:], second[1:])
            report = json.loads((p["out"] / item["name"] / "report.json").read_text())
            self.assertEqual(report["commands"], item["commands"])
            self.assertEqual(report["quality_kl"], [0] * 8)
            self.assertEqual(result["quality_kl"][item["name"]], report["quality_kl"])
            self.assertEqual(report["gates"]["kld"]["limit"], 0.006)
            self.assertTrue(report["gates"]["zero_ssd"]["pass"])
            self.assertEqual("".join(r["side"] for r in report["runs"]), "ABBAAB")
            case = result["cases"][item["name"].removesuffix("_trace")]
            for run in report["quality_runs"] + report["runs"]:
                self.assertEqual(run["binary_sha256"], expected[run["side"]])
            for run in report["runs"]:
                self.assertEqual(run["output_sha256_le_i32"], case["output_sha256_le_i32"])

    def test_dry_run_pin_rejects_changed_inputs_builds_or_settings_before_launch(self):
        a, b, args = self.binary_pair()
        p = self.paths
        plan = a.with_name("preview.json")
        with patch.object(suite.bench.subprocess, "run", side_effect=AssertionError("launched")):
            self.assertEqual(suite.main(args + ["--dry-run"]), 0)
            plan.write_text(self.stdout.getvalue())
            pinned = args + ["--require-plan", str(plan)]
            for path in (a, b, p["ple"], p["code"], p["mtp"] / "dense.bin"):
                data = path.read_bytes()
                with self.subTest(path=path):
                    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                    self.assertEqual(suite.main(pinned), 1)
                    self.assertIn("dry-run plan", self.stderr.getvalue())
                    self.stderr.seek(0)
                    self.stderr.truncate()
                path.write_bytes(data)
            self.assertEqual(suite.main(pinned + ["--repeats", "4"]), 1)
            with patch.dict(os.environ, {"ROCR_VISIBLE_DEVICES": "other"}):
                self.assertEqual(suite.main(pinned), 1)
            self.assertFalse(p["out"].exists())

    def test_binary_drift_and_same_size_input_edits_are_fatal(self):
        a, b, args = self.binary_pair()
        source = a.read_text()
        for name in ("binary", "ple", "long"):
            path = b if name == "binary" else self.paths[name]
            original = path.read_bytes()
            out = self.paths["out"].with_name("drift-" + name)
            a.write_text(source + f"\np=Path({str(path)!r})\n"
                         "s=p.stat()\np.write_bytes(b'X'+p.read_bytes()[1:])\n"
                         "os.utime(p, ns=(s.st_atime_ns,s.st_mtime_ns))\n")
            with self.subTest(name=name), patch.object(suite.bench, "swap", return_value=(0, 0, 0)), \
                    patch.object(suite.bench, "swap_used_kib", return_value=0):
                self.stderr.seek(0)
                self.stderr.truncate()
                self.assertEqual(suite.main(args + ["--out", str(out)]), 1)
                self.assertIn("input changed", self.stderr.getvalue())
                self.assertFalse((out / "ja" / "quality-B.log").exists())
                self.assertFalse((out / "suite.json").exists())
            path.write_bytes(original)

    def test_binary_kld_repeated_and_traced_output_divergence_abort(self):
        _, b, args = self.binary_pair()
        original = b.read_text()
        for i, (old, new, reason) in enumerate((
            ("bytes(248320 * 4)", "struct.pack('<f', 20) + bytes(248319 * 4)", "KL"),
            ("str(i % 23)", "str(42 if i == 255 and Path(__file__).with_suffix('.seen').exists() else i % 23)",
             "greedy output"),
            ("str(i % 23)", "str(42 if trace and i == 2047 else i % 23)", "tracing modes"),
        )):
            out = self.paths["out"].with_name(f"diverged{i}")
            b.write_text(original.replace(old, new) + "\nif not quality: Path(__file__).with_suffix('.seen').touch()\n")
            with self.subTest(reason=reason), patch.object(suite.bench, "swap", return_value=(0, 0, 0)), \
                    patch.object(suite.bench, "swap_used_kib", return_value=0):
                self.stderr.seek(0)
                self.stderr.truncate()
                self.assertEqual(suite.main(args + ["--out", str(out)]), 1)
                self.assertIn(reason, self.stderr.getvalue())
                if reason == "greedy output":
                    self.assertTrue((out / "ja" / "2-B.log").exists())
                self.assertFalse((out / "suite.json").exists())

    def test_preview_preserves_full_prompts_budgets_and_untraced_controls(self):
        with patch.object(suite.bench.subprocess, "run", side_effect=AssertionError("engine launched")):
            self.assertEqual(suite.main(self.args + ["--dry-run"]), 0, self.stderr.getvalue())
        plan = json.loads(self.stdout.getvalue())
        self.assertFalse(self.paths["out"].exists())
        self.assertEqual(plan["status"], "dry-run")
        self.assertEqual(plan["workload"], "thinking")
        self.assertEqual([(c["prompt_tokens"], c["max_new"], c["decode_bin_tokens"]) for c in plan["plan"]],
                         [(3, 256, 0), (3, 256, 0), (32768, 2048, 0), (32768, 2048, 1024),
                          (32768, 8192, 0), (32768, 8192, 1024)])
        for case in plan["plan"]:
            for cmd in case["commands"].values():
                self.assertEqual(cmd[cmd.index("--max-context") + 1], "40960")
                self.assertIn("--stop-eos", cmd)
                self.assertEqual(cmd[cmd.index("--max-new") + 1], str(case["max_new"]))

    def test_invalid_inputs_never_launch_or_create_partial_suite(self):
        p = self.paths
        with patch.object(suite.bench.subprocess, "run", side_effect=AssertionError("engine launched")):
            for args in (["--max-context", "40959"], ["--repeats", "2"], ["--long", str(p["ja"])]):
                self.assertNotEqual(suite.main(self.args + args), 0)
            p["long"].write_text("1 " * 32768)
            self.assertNotEqual(suite.main(self.args), 0)
            self.assertEqual(suite.main(self.args + ["--workload", "generation", "--dry-run"]), 0)
            p["code"].write_text("1 2 3")  # same IDs as JA with different separators
            self.assertNotEqual(suite.main(self.args + ["--workload", "generation"]), 0)
            self.assertFalse(p["out"].exists())

    def test_missing_native_marker_or_spill_counter_cannot_produce_verdict(self):
        p = self.paths
        for i, marker in enumerate(("strata generate: native pack:", "strata generate: PLE on,",
                                    "prefill expert file bytes:")):
            out = p["out"].with_name(f"blocked{i}")
            p["binary"].write_text(ENGINE.replace(marker, "absent:"))
            with self.subTest(marker=marker), patch.object(suite.bench, "swap", return_value=(0, 0, 0)), \
                    patch.object(suite.bench, "swap_used_kib", return_value=0):
                self.assertEqual(suite.main(self.args + ["--out", str(out)]), 1)
                self.assertFalse((out / "suite.json").exists())

    def test_changed_files_cannot_borrow_same_size_cached_digest(self):
        p = self.paths["binary"]
        cache = {}
        stamp = suite.bench.input_stamp(p)
        self.assertEqual(suite.bench.input_hash(p, stamp, cache), hashlib.sha256(p.read_bytes()).hexdigest())
        p.write_bytes(bytes(p.stat().st_size))
        with self.assertRaises(ValueError):
            suite.bench.input_hash(p, suite.bench.input_stamp(p), cache)
        with self.assertRaises(ValueError):
            suite.bench.input_hash(p, stamp, cache)

    def test_full_cli_keeps_spans_and_untraced_timings_separate(self):
        p = self.paths
        with patch.object(suite.bench, "swap", return_value=(0, 0, 0)), \
                patch.object(suite.bench, "swap_used_kib", return_value=0), \
                patch.object(suite.bench, "sha", wraps=suite.bench.sha) as sha:
            self.assertEqual(suite.main(self.args), 0, self.stderr.getvalue())
        for path in (p["binary"], p["native"], p["pack"] / "experts.bin", p["pack"] / "dense.bin"):
            self.assertEqual(sum(call.args[0] == path for call in sha.call_args_list), 1)
        result = json.loads((p["out"] / "suite.json").read_text())
        self.assertFalse(result["adoption"])
        screen = result["screen"]
        self.assertIn("ja.decode_ms", screen["untraced_regressions"])
        self.assertNotIn("code.decode_ms", screen["untraced_regressions"])
        self.assertNotIn("long_8192.decode_ms", screen["untraced_regressions"])
        self.assertIn("long_8192@8192", screen["trace_slowdowns"])
        self.assertNotIn("long_8192@1024", screen["trace_slowdowns"])
        self.assertEqual(set(result["cases"]), {"ja", "code", "long_2048", "long_8192"})
        for key, n in (("long_2048", 2048), ("long_8192", 8192)):
            case = result["cases"][key]
            self.assertEqual(case["untraced"]["prefill_ms"]["A"]["median"], 1)
            self.assertEqual(case["untraced"]["ttft_ms"]["B"]["median"], 1.6)
            self.assertGreater(case["untraced"]["process_seconds"]["A"]["median"], 0)
            bins = case["trace"]["bins"]
            self.assertEqual(len(bins), n // 1024)
            self.assertEqual(bins[0]["A"]["last_token"], [1024] * 3)
            self.assertEqual(bins[1]["A"]["first_token"], [1025] * 3)
            self.assertEqual(bins[-1]["B"]["last_token"], [n] * 3)
            self.assertEqual(sum(b["A"]["tokens"][0] for b in bins), n - 1)
            self.assertEqual(bins[0]["tok_s"]["paired_B_over_A"]["median"], 1)
            self.assertAlmostEqual(bins[0]["tok_s"]["A"]["median"], 1000000)
        self.assertEqual(len(list(p["out"].rglob("*.trace"))), 12)
        self.assertFalse(list(p["out"].rglob("*.logs.bin")))


class TimingChecks(unittest.TestCase):
    def test_no_eos_or_changed_trace_or_silent_thinking_exit(self):
        for ids in ([1, 248044, 3], [1, 248046, 3], [1, 248069, 3], [1, 248068, 3]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                suite.check_ids(ids, 3, True, None)
        suite.check_ids([1, 248069, 3], 3, False, None)
        for ids in ([248046, 1, 2], [1, 2], [1, 3, 2]):
            with self.assertRaises(ValueError):
                suite.check_ids(ids, 3, False, [1, 2, 3])

    def test_incomplete_screens_and_impossible_engine_clocks_are_blocked(self):
        with self.assertRaises(ValueError):
            suite.screen({})
        metrics = dict(process_seconds=0.100, ttft_ms=55, prefill_ms=50, decode_ms=50)
        suite.check_times(metrics)
        for change in (dict(ttft_ms=101), dict(decode_ms=51), dict(prefill_ms=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                suite.check_times({**metrics, **change})

    def test_no_masking_regressions_and_no_invalid_times(self):
        # Median of paired ratios, not ratio of two medians.
        runs = [dict(side=s, value=v) for s, v in zip("ABBAAB", [10, 11, 22, 20, 21, 10])]
        result = suite.paired(runs, lambda r: r["value"])
        self.assertAlmostEqual(result["paired_B_over_A"]["median"], 1.1)
        self.assertEqual(result["A"]["median"], 20)
        self.assertEqual(result["B"]["median"], 11)
        for bad in (float("inf"), float("nan"), -1, 0, True):
            with self.assertRaises(ValueError):
                suite.paired([dict(runs[0], value=bad)] + runs[1:], lambda r: r["value"])
        for invalid in (runs[:-1], runs[:2] * 3):
            with self.assertRaises(ValueError):
                suite.paired(invalid, lambda r: r["value"])

    def test_tail_cannot_overrun_context_even_if_accept_totals_agree(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace"
            path.write_text("5 4 1 10.0 0 0 0 0\n")
            text = "speculation  2 rounds of 5, drafts accepted 4 of 4 (1.000)"
            with self.assertRaisesRegex(ValueError, "context"):
                suite.bench.decode_bins(path, text, 3, 1024, 11, context_left=3)


if __name__ == "__main__":
    unittest.main()
