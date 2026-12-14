"""CPU-only checks; run python3 tools/test_bench_swift_q4lite.py."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import bench_swift_q4lite as bench
else:
    import bench_swift_q4lite as bench


def gguf(tensors):
    data = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 0)
    for name, kind in tensors.items():
        data += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<IQQIQ", 2, 32, 4, kind, 0)
    return data


class SwiftFiles(unittest.TestCase):
    def setUp(self):
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        capture = contextlib.ExitStack()
        self.addCleanup(capture.close)
        capture.enter_context(contextlib.redirect_stdout(self.stdout))
        capture.enter_context(contextlib.redirect_stderr(self.stderr))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.paths = {k: root / name for k, name in {
            "binary": "strata", "native": "Swift-Heretic-trunk40.gguf",
            "ple": "Qwen4-35B-A3B-PLE-Q8_0.gguf", "pack": "pack",
            "mtp": "mtp-rt-q4", "vocab": "draft_vocab_ja_code_95k.bin",
            "profile": "expert-profile.bin", "tokens": "ja tokens.txt", "out": "out",
        }.items()}
        p = self.paths
        pack, mtp = p["pack"], p["mtp"]
        pack.mkdir()
        mtp.mkdir()
        p["binary"].write_text("""#!/usr/bin/env python3
import os, struct, sys
print('strata mtp: draft head over 4 tokens (1.1 MiB)', file=sys.stderr)
if 'STRATA_LOGITS_DUMP' in os.environ:
    with open(os.environ['STRATA_LOGITS_DUMP'], 'wb') as dump:
        for seq in range(2):
            dump.write(struct.pack('<4iq', 0x53474F4C, 1, 4, seq, 2 + seq))
            dump.write(struct.pack('<4f', 2, 0, 1, 0))
print('prompt  : 1 2 3')
print('output  : 3 1')
print('resident RAM   1.00 GiB of experts in RAM, 0 exchanged with the VRAM tier, 0 blob reads from the file')
print('expert tiers   decode: RAM 2 blobs, files 0 blobs, 0.0 MB read from the files')
print('decode  2 tokens in 33.1 ms  ->  60.42 tok/s')
print('prefill  2 tokens in 0.5 ms  ->  4221.60 tok/s  (time to first token 4.4 ms)')
""")
        p["binary"].chmod(0o700)
        tensors = {f"blk.{i}.ffn_{role}_exps.weight": 18 for i in range(40)
                   for role in ("gate", "up", "down")}
        tensors["blk.0.ssm_in.weight"] = 12
        tensors["output.weight"] = 14
        p["native"].write_bytes(gguf(tensors))
        p["ple"].write_bytes(gguf({"per_layer_token_embd.weight": 8}))
        p["tokens"].write_text("1,2,3")
        p["vocab"].write_bytes(struct.pack("<4i", 0, 2, 3, 1))
        p["profile"].write_bytes(b"profile")
        for file in (pack / "dense.bin", pack / "experts.bin", mtp / "experts.bin",
                     mtp / "dense.bin", mtp / "dense.txt"):
            file.write_bytes(b"x")
        (mtp / "experts.txt").write_text("format native\ngu_type 2\nd_type 2\n")
        (pack / "index.txt").write_text("output.weight 0 0 0 0 0 0 1024 4 0 8 0 32\n")
        index = "".join(f"{i} 18 18 0 1 0 0 0\n" for i in range(40))
        (pack / "native_experts.txt").write_text(index)
        (pack / "conversions.json").write_text(json.dumps({
            "compat_bf16": True, "source_shards": [{"name": p["native"].name, "size": p["native"].stat().st_size}],
        }))
        (pack / "experts.bin.src.json").write_text(json.dumps({
            "schema": 1, "bytes": 1, "shards": [{"name": p["native"].name, "size": p["native"].stat().st_size}],
            "native_experts_sha256": hashlib.sha256(index.encode()).hexdigest(),
        }))
        self.args = [arg for k, v in p.items() for arg in ("--" + k, str(v))]
        self.args.extend(["--arm", "commit-split", "--max-new", "2"])


class SwiftBench(SwiftFiles):
    def run_bench(self, *args):
        with patch.object(bench, "swap", return_value=(0, 0)):
            return bench.main(self.args + list(args))

    def test_real_subprocess_and_alternating_order(self):
        blocked = {"STRATA_SH_STREAM": "1", "GPU_MAX_HW_QUEUES": "2", "HSA_OVERRIDE_GFX_VERSION": "11.0.0"}
        with patch.dict("os.environ", blocked):
            for key in blocked:
                self.assertNotIn(key, bench.clean_env())
            self.assertEqual(self.run_bench(), 0)
        out = self.paths["out"]
        report = json.loads((out / "report.json").read_text())
        self.assertEqual([r["side"] for r in report["runs"]], list("ABBAAB"))
        self.assertEqual(report["quality_kl"], [0, 0])
        self.assertEqual(report["summary"]["A"]["decode"]["median"], 60.42)
        self.assertNotIn("--expert-profile-save", report["commands"]["A"])
        self.assertEqual(report["commands"]["A"], report["commands"]["B"])
        self.assertEqual(report["env"]["A"]["STRATA_GDN_COMMIT_SPLIT"], "0")
        self.assertEqual(report["env"]["B"]["STRATA_GDN_COMMIT_SPLIT"], "1")
        self.assertEqual(report["env"]["B"]["STRATA_HIP_SAFE_CAP_MIB"], "15360")
        self.assertIn("direct", report["commands"]["A"])
        self.assertNotEqual(self.run_bench(), 0)  # no clobber

    def test_spec_depth_real_subprocess_requires_matching_dispatch(self):
        path = self.paths["binary"]
        original = path.read_text()
        # Existing fake engine provides exact greedy output and KLD fixtures.
        self.assertNotEqual(self.run_bench("--arm", "spec-2", "--dry-run", "--decode-bin-tokens", "8"), 0)
        self.assertNotEqual(self.run_bench("--arm", "spec-2", "--out", str(path.parent / "missing-spec")), 0)
        path.write_text(original + '\nimport sys\nwidth = sys.argv[sys.argv.index("--spec") + 1]\n'
                        'print(f"speculation  2 rounds of {width}, drafts accepted 1 of 1 (1.000), 1.50 tokens per round")\n')
        self.assertEqual(self.run_bench("--arm", "spec-2"), 0, self.stderr.getvalue())
        report = json.loads((self.paths["out"] / "report.json").read_text())
        for side in "AB":
            argv = report["commands"][side]
            self.assertEqual(argv[argv.index("--suffix-draft") + 1], "0")
            self.assertEqual(argv[argv.index("--spec") + 1], "3" if side == "A" else "2")
            self.assertEqual(report["summary"][side]["spec_acceptance"]["median"], 1.0)
        self.assertEqual(report["env"]["A"], report["env"]["B"])
        self.assertTrue(all(r["speculation"]["width"] == (3 if r["side"] == "A" else 2)
                            for r in report["runs"]))

    def test_time_evidence_and_duplicate_or_contradictory_counters(self):
        text = "\n".join(line[7:-2] for line in self.paths["binary"].read_text().splitlines()
                         if line.startswith("print('") and line.endswith("')"))
        for bad in (text.replace("0.0 MB", "1.5 MB"),
                    text.replace("4.4 ms", "nan ms"),
                    text + "\nresident RAM   0.00 GiB, 2 blob reads from the file",
                    text + "\noutput  : 1 3",
                    text + "\ndecode  3 tokens in 2 ms  ->  1500 tok/s"):
            with self.subTest(log=bad), self.assertRaises(ValueError):
                bench.parse(bad, [1, 2, 3], 2)
        _, metrics = bench.parse(text, [1, 2, 3], 2)
        self.assertEqual((metrics["ttft_ms"], metrics["prefill_ms"], metrics["decode_ms"]),
                         (4.4, 0.5, 33.1))

    def test_swap_already_in_use_cannot_be_marked_clean_when_it_drops(self):
        with patch.object(bench, "swap_used_kib", side_effect=[512, 0] + [0] * 14):
            self.assertEqual(self.run_bench(), 0)
        report = json.loads((self.paths["out"] / "report.json").read_text())
        self.assertEqual(report["gates"]["zero_ssd"], {"pass": False, "max_swap_used_kib": 512})
        meminfo = self.paths["tokens"]
        meminfo.write_text("SwapTotal: 128 kB\nSwapFree: 129 kB\n")
        with self.assertRaises(ValueError):
            bench.swap_used_kib(meminfo)

    def test_timed_trace_only_and_first_token_is_not_double_counted(self):
        path = self.paths["binary"]
        path.write_text(path.read_text() + """
if 'STRATA_SPEC_TRACE' in os.environ:
    assert 'STRATA_LOGITS_DUMP' not in os.environ
    with open(os.environ['STRATA_SPEC_TRACE'], 'w') as f:
        print("3 2 0 12.000 0.10 0.20", file=f)
print("speculation  2 rounds of 3, drafts accepted 2 of 2 (1.000), 2.00 tokens per round")
""")
        self.assertEqual(self.run_bench("--decode-bin-tokens", "1024"), 0, self.stderr.getvalue())
        report = json.loads((self.paths["out"] / "report.json").read_text())
        self.assertEqual(report["summary"]["B"]["ttft_ms"]["median"], 4.4)
        self.assertEqual(report["summary"]["A"]["prefill_ms"]["median"], 0.5)
        self.assertEqual(report["summary"]["A"]["decode_ms"]["median"], 33.1)
        self.assertEqual(len(list(self.paths["out"].glob("*.trace"))), 6)
        for run in report["runs"]:
            # The final verification window can accept beyond --max-new. Count emitted tokens only.
            self.assertEqual(run["decode_bins"][0]["tokens"], 1)
            self.assertAlmostEqual(run["decode_bins"][0]["tok_s"], 1000 / 12)

    def test_long_decode_whole_round_bins_reject_partial_or_malformed_trace(self):
        path = self.paths["tokens"]
        line = "3 2 0 15.000 0.3 0.4\n"
        rounds = 2731  # 8191 after TTFT, with two surplus accepted drafts in the last window
        text = f"speculation  {rounds + 1} rounds of 3, drafts accepted 5462 of 5462 (1.000)"
        path.write_text(line * rounds)
        bins = bench.decode_bins(path, text, 8192, 1024, 40980.0)
        self.assertEqual(len(bins), 8)
        self.assertEqual(sum(b["tokens"] for b in bins), 8191)
        self.assertEqual(sum(b["rounds"] for b in bins), rounds)
        self.assertEqual((bins[0]["first_token"], bins[-1]["last_token"]), (2, 8192))
        self.assertAlmostEqual(bins[0]["tok_s"], 200)
        for bad in (line * (rounds - 1), line.replace("15.000", "nan"), "3 3 0 15.0 0.3 0.4\n"):
            path.write_text(bad)
            with self.assertRaises(ValueError):
                bench.decode_bins(path, text, 8192, 1024, 40980.0)

    def test_verify_is_streamed_but_still_checks_the_truncated_last_window(self):
        path = self.paths["tokens"]
        path.write_bytes(struct.pack("<4iq2f", 0x53474F4C, 1, 2, 0, 2, 3, 4)
                         + struct.pack("<4iq2f", 0x53474F4C, 2, 2, 1, 3, 5, 6))
        rows = bench.committed(path, 2, 2, 2)
        self.assertEqual(list(next(rows)), [3, 4])
        with self.assertRaises((ValueError, EOFError)):
            list(rows)

    def test_auto_vram_is_identical_for_both_sides(self):
        evidence = {"cap_mib": 15872, "reason": "fixture", "pci": "0000:03:00.0"}
        with patch.object(bench, "detect_vram", return_value=evidence):
            self.assertEqual(self.run_bench("--dry-run", "--vram-profile", "auto"), 0)
        plan = json.loads(self.stdout.getvalue())
        self.assertEqual(plan["profile"], "Linux-ROCm10.2-headless")
        self.assertEqual(plan["vram"], evidence)
        for side in "AB":
            self.assertEqual(plan["env"][side]["STRATA_HIP_SAFE_CAP_MIB"], "15872")

    def test_auto_vram_refuses_hotplug_before_process(self):
        with patch.object(bench, "detect_vram", side_effect=[
                {"cap_mib": 15872, "pci": "0000:03:00.0"}, {"cap_mib": 15360}]), \
                patch.object(bench.subprocess, "run") as engine:
            self.assertEqual(self.run_bench("--vram-profile", "auto"), 1)
            engine.assert_not_called()
        self.assertIn("headless evidence changed", self.stderr.getvalue())

    def test_dry_run_and_presence_only_flag(self):
        self.assertEqual(self.run_bench("--dry-run", "--arm", "kquant-all"), 0)
        self.assertFalse(self.paths["out"].exists())
        a, b = bench.arm_env("kquant-all")
        self.assertNotIn("STRATA_RDNA_KQ_ALL", a)
        self.assertEqual(b["STRATA_RDNA_KQ_ALL"], "1")
        self.assertEqual(a["STRATA_RDNA_Q6K"], "1")

    def test_swift_core_optins_dry_run(self):
        for arm, flag, value, common in (
            ("gdn-rolling", "GDN_ROLLING_COMMIT", "1", {"GDN_COMMIT_SPLIT": "1", "GDN_FUSE_HISTORY": "0"}),
            ("gdn-history", "GDN_FUSE_HISTORY", "1", {"GDN_ROLLING_COMMIT": "1"}),
            ("topk-mid", "SWIFT_TOPK_MID", "6", {"VERIFY_DEVICE_HITS": "1"}),
            ("topk-mass", "SWIFT_TOPK_MASS", "0.92", {"VERIFY_DEVICE_HITS": "1"}),
            ("resident-router", "SWIFT_RESIDENT_MARGIN", "0.125", {"VERIFY_DEVICE_HITS": "1"}),
        ):
            with self.subTest(arm=arm):
                self.stdout.seek(0)
                self.stdout.truncate()
                self.assertEqual(self.run_bench("--dry-run", "--arm", arm), 0)
                report = json.loads(self.stdout.getvalue())
                self.assertNotEqual(report["env"]["A"].get("STRATA_" + flag), value)
                self.assertEqual(report["env"]["B"]["STRATA_" + flag], value)
                for key, val in common.items():
                    self.assertEqual(report["env"]["A"]["STRATA_" + key], val)
                    self.assertEqual(report["env"]["B"]["STRATA_" + key], val)
                if arm.startswith("topk") or arm == "resident-router":
                    for args in report["commands"].values():
                        self.assertEqual(args[args.index("--pcie-frac") + 1], "0")

    def test_long_context_and_kv_hot_arm(self):
        self.paths["tokens"].write_text("1 " * 32769)
        args = ("--dry-run", "--arm", "kv-hot", "--max-context", "65536", "--kv-resident", "16384")
        self.assertEqual(self.run_bench(*args), 0)
        report = json.loads(self.stdout.getvalue())
        self.assertNotIn("STRATA_KV_HOT_RECENT", report["env"]["A"])
        self.assertEqual(report["env"]["B"]["STRATA_KV_HOT_RECENT"], "8192")
        for command in report["commands"].values():
            self.assertEqual(command[command.index("--max-context") + 1], "65536")
            self.assertEqual(command[command.index("--kv-resident") + 1], "16384")
        self.assertNotEqual(self.run_bench(*args, "--kv-resident", "65536"), 0)

    def test_kv_cold_requires_complete_pages_and_real_matching_host_evidence(self):
        args = ("--dry-run", "--arm", "kv-cold-q4", "--kv-resident", "8192")
        # Last token is a verification input; a partial page is not cold.
        self.paths["tokens"].write_text("2 " * (8192 + 16 + 4))
        self.assertNotEqual(self.run_bench(*args), 0)
        self.paths["tokens"].write_text("2 " * (8192 + 16 + 4 + 1))
        self.assertEqual(self.run_bench(*args), 0)
        stream = "strata generate: KV streaming: 8192 of 32768 cells per QSA layer in VRAM"
        cold = "strata: KV cold Q4_64: 2048 bytes saved in this host layer, 12345 bytes pinned\n"

        def check(text, side="B"):
            return bench.kv_evidence(text, "kv-cold-q4", side, 8192, 32768, 8213)
        self.assertEqual(check(cold + stream)["cold_bytes_per_layer"], 2048)
        self.assertEqual(check(stream, "A")["cold_bytes_per_layer"], 0)
        for invalid in (stream, cold + stream.replace("8192", "4096"),
                        cold.replace("2048", "1024") + stream, cold + stream + "\n" + stream):
            with self.subTest(log=invalid), self.assertRaises(ValueError):
                check(invalid)
        with self.assertRaises(ValueError):
            check(cold + stream, "A")

    def test_compute_profile_wraps_only_explicit_treatment(self):
        self.assertNotEqual(self.run_bench("--dry-run", "--arm", "compute-profile"), 0)
        self.assertNotEqual(self.run_bench("--dry-run", "--arm", "compute-profile", "--compute-card", "../card2"), 0)
        self.assertEqual(self.run_bench("--dry-run", "--arm", "compute-profile", "--compute-card", "card2"), 0)
        report = json.loads(self.stdout.getvalue())
        a, b = (report["commands"][side] for side in "AB")
        self.assertTrue(b[1].endswith("RUN-WITH-GFX1101-COMPUTE-PROFILE.sh"))
        self.assertEqual(b[2:6], ["--gpu-profile-only", "--card", "card2", "--"])
        self.assertEqual(b[6:10], ["timeout", "--signal=TERM", "--kill-after=10s", "1800s"])
        self.assertEqual(b[10:], a)

    def test_specialized_layer_and_changed_mall_are_explicit(self):
        self.assertNotEqual(self.run_bench("--dry-run", "--arm", "nibble-layer"), 0)
        self.assertNotEqual(self.run_bench("--dry-run", "--arm", "nibble-layer", "--nibble-layer", "40"), 0)
        self.assertEqual(self.run_bench("--dry-run", "--arm", "nibble-layer", "--nibble-layer", "0"), 0)
        report = json.loads(self.stdout.getvalue())
        self.assertNotIn("STRATA_HIP_NIBBLE_LAYER", report["env"]["A"])
        self.assertEqual(report["env"]["B"]["STRATA_HIP_NIBBLE_LAYER"], "0")
        a, b = bench.arm_env("mall-cold")
        self.assertEqual(a["STRATA_L2_PF"], "0")
        self.assertEqual(b["STRATA_L2_PF"], "2")
        self.assertEqual(b["STRATA_SWIFT_MALL_COLD"], "1")

    def test_deny_mix_s_and_stale_pack(self):
        for field, name in (("binary", "strata-mix"), ("native", "Swift-mix-s.gguf"), ("ple", "PLE-Q5_1.gguf"),
                            ("mtp", "mix_s"), ("pack", "MIX-S-pack")):
            with self.subTest(field=field):
                path = self.paths[field]
                link = path.with_name(name)
                link.symlink_to(path)
                self.assertNotEqual(self.run_bench("--dry-run", "--" + field, str(link)), 0)
        with self.paths["native"].open("ab") as f:
            f.write(b"x")
        self.assertNotEqual(self.run_bench("--dry-run"), 0)

    def test_spill_swap_truncation_and_wrong_ids_rejected(self):
        path = self.paths["binary"]
        script = path.read_text()
        for i, (needle, bad) in enumerate([("files 0 blobs", "files 2 blobs"),
                                          ("0 blob reads", "1 blob reads"),
                                          ("resident RAM", "resident ?"),
                                          ("<4f', 2,", "<3f',"),
                                          ("3 1'", "3 2' if os.environ['STRATA_GDN_COMMIT_SPLIT']=='1' else 'output  : 3 1'"),
                                          ("2, 0, 1, 0", "2, 0, float('nan'), 0"),
                                          ("2, 0, 1, 0", "2, float(os.environ['STRATA_GDN_COMMIT_SPLIT']), 1, 0")]):
            with self.subTest(needle=needle, bad=bad):
                path.write_text(script.replace(needle, bad))
                self.assertNotEqual(self.run_bench("--out", str(path.parent / str(i))), 0)
        path.write_text(script)
        with patch.object(bench, "swap", side_effect=[(1, 1), (1, 2)]):
            self.assertNotEqual(bench.main(self.args), 0)

    def test_swift_lt_requires_actual_warmed_dispatch(self):
        path = self.paths["binary"]
        table = path.with_name("lt.txt")
        args = ("--arm", "lt-warm", "--lt-tuning", str(table))
        self.assertNotEqual(self.run_bench("--dry-run", "--arm", "lt-warm"), 0)
        header = "STRATA_HIPBLASLT_TUNING_V1 gfx1101 100500\n"
        table.write_text(header + "f16 10240 2560 10240 8192 42\n")
        self.assertNotEqual(self.run_bench("--dry-run", *args), 0)
        table.write_text(header + "f16 8192 2048 8192 8192 42\n")
        self.assertNotEqual(self.run_bench(*args, "--out", str(path.parent / "zero-hits")), 0)
        path.write_text(path.read_text() +
                        'print("prefill gemm: Swift Lt launch warmed=" + os.environ["STRATA_SWIFT_HIPBLASLT_WARM"] '
                        '+ " dtype=f16 T=2 N=8192 K=2048 solution=42", file=sys.stderr)\n')
        self.assertEqual(self.run_bench(*args), 0)
        report = json.loads((self.paths["out"] / "report.json").read_text())
        self.assertEqual(report["lt_keys"], ["f16 2 8192 2048 42"])
        self.assertGreater(report["summary"]["A"]["process_seconds"]["min"], 0)
        original = path.read_text()
        path.write_text(original.replace("2, 0, 1, 0", "2, float(os.environ['STRATA_SWIFT_HIPBLASLT_WARM'])*1e-5, 1, 0"))
        self.assertNotEqual(self.run_bench(*args, "--out", str(path.parent / "different-logits")), 0)
        path.write_text(original)
        for side in "AB":
            self.assertEqual(report["env"][side]["STRATA_HIPBLASLT_TUNING"], str(table.resolve()))
        path.write_text(path.read_text().replace('solution=42"', 'solution=42" + os.environ["STRATA_SWIFT_HIPBLASLT_WARM"]'))
        self.assertNotEqual(self.run_bench(*args, "--out", str(path.parent / "mismatch")), 0)

    def test_verify_positions_exclude_rejected_rows(self):
        file = self.paths["out"]
        file.write_bytes(struct.pack("<4iq6f", 0x53474F4C, 3, 2, 0, 2, 1, 2, 3, 4, 55, 66)
                         + struct.pack("<4iq2f", 0x53474F4C, 1, 2, 1, 4, 5, 6))
        self.assertEqual([list(row) for row in bench.committed(file, 2, 3, 2)],
                         [[1, 2], [3, 4], [5, 6]])
        with self.assertRaises(ValueError):
            list(bench.committed(file, 2, 4, 2))

    def test_arm_contracts(self):
        for arm in bench.ARMS:
            self.stdout.seek(0)
            self.stdout.truncate()
            opts = ["--dry-run", "--arm", arm]
            if arm == "profile":
                candidate = self.paths["profile"].with_name("swift.bin")
                candidate.write_bytes(b"candidate")
                opts.extend(["--candidate-profile", str(candidate)])
            if arm == "lt-warm":
                table = self.paths["profile"].with_name("lt.txt")
                table.write_text("STRATA_HIPBLASLT_TUNING_V1 gfx1101 100500\nf16 8192 2048 8192 8192 42\n")
                opts.extend(["--lt-tuning", str(table)])
            if arm == "compute-profile":
                opts.extend(["--compute-card", "card2"])
            if arm == "nibble-layer":
                opts.extend(["--nibble-layer", "4"])
            if arm == "ple-copy":
                self.paths["tokens"].write_text("2 " * 16386)
            if arm in bench.STREAMED_KV_ARMS:
                self.paths["tokens"].write_text("2 " * 16386)
                opts.extend(["--kv-resident", "8192"])
            self.assertEqual(self.run_bench(*opts), 0, arm)
            plan = json.loads(self.stdout.getvalue())
            a, b = (plan["commands"][side] for side in "AB")
            self.assertEqual("--mtp-q4" in a, arm == "q4-packed")
            self.assertEqual("--mtp-q4" in b, arm in ("q4-packed", "q4-head"))
            self.assertEqual(a == b, arm not in ("profile", "q4-head", "compute-profile", "spec-2", "spec-4"))
            self.assertEqual(plan["env"]["A"] == plan["env"]["B"], arm in ("profile", "q4-head", "compute-profile", "spec-2", "spec-4"))
            self.assertNotIn("STRATA_MTP_ROOM_MIN", plan["env"]["A"])
            self.assertNotIn("--kv-grow", a)

    def test_mislabeled_ple_and_mtp(self):
        self.paths["ple"].write_bytes(gguf({"per_layer_token_embd.weight": 6}))
        self.assertNotEqual(self.run_bench("--dry-run"), 0)
        self.assertIn("not a Q8_0", self.stderr.getvalue())
        self.paths["ple"].write_bytes(gguf({"per_layer_token_embd.weight": 8}))
        (self.paths["mtp"] / "experts.txt").write_text("gu_type 2\nd_type 8\n")
        self.assertNotEqual(self.run_bench("--dry-run"), 0)
        self.assertIn("expected Q4_0", self.stderr.getvalue())

    def test_profile_and_stream_guards(self):
        for extra in (["--arm", "profile"], ["--arm", "profile", "--candidate-profile",
                       str(self.paths["profile"])], ["--arm", "ple-copy"], ["--arm", "dpp"]):
            self.assertNotEqual(self.run_bench(*extra), 0)


    def test_round5_kld_nan_swap_used_needle_and_mall_cap(self):
        # NaN on row 1+ must NEVER be swallowed by max([0.0, nan]) <= 0.006.
        with self.assertRaises(ValueError):
            bench.check_kld_gate([0.0, float("nan")])
        self.assertEqual(bench.check_kld_gate([0.0, 0.006]), 0.006)

        # mall-cold arm must carry <= 52 MiB safe cap.
        a, b = bench.arm_env("mall-cold")
        self.assertEqual(b["STRATA_L2_PF_MIB"], "52")
        self.assertEqual(a["STRATA_L2_PF"], "0")

        # SwapUsed growth during a launch must abort the run.
        with patch.object(bench, "swap", return_value=(0, 0)),                 patch.object(bench, "swap_used_kib", side_effect=[0, 256]):
            self.assertEqual(bench.main(self.args + ["--out", str(self.paths["out"].with_name("swap-grow"))]), 1)
        self.assertIn("SwapUsed grew", self.stderr.getvalue())

        # Structured gates reporting including Needle 3/3.
        with patch.object(bench, "swap", return_value=(0, 0)),                 patch.object(bench, "swap_used_kib", return_value=0):
            self.assertEqual(bench.main(self.args + [
                "--out", str(self.paths["out"].with_name("gated")),
                "--needle-passed", "3", "--needle-total", "3",
            ]), 0)
        report = json.loads((self.paths["out"].with_name("gated") / "report.json").read_text())
        self.assertTrue(report["gates"]["kld"]["pass"])
        self.assertEqual(report["gates"]["kld"]["limit"], 0.006)
        self.assertTrue(report["gates"]["zero_ssd"]["pass"])
        self.assertEqual(report["gates"]["zero_ssd"]["max_swap_used_kib"], 0)
        self.assertTrue(report["gates"]["needle"]["pass"])
        self.assertEqual(report["gates"]["needle"]["status"], "pass")

        # Invalid partial or out-of-range needle flags are rejected.
        self.assertEqual(self.run_bench("--dry-run", "--needle-passed", "3"), 1)
        self.assertEqual(self.run_bench("--dry-run", "--needle-passed", "4", "--needle-total", "3"), 1)



    def test_round7_kld_bool_negative_limit_and_swap_meminfo_guards(self):
        # Booleans, negative KL, Inf, and invalid limits must all be rejected.
        for bad_kls in ([False], [True], [-1e-6], [float("inf")], [float("-inf")], ["0.0"]):
            with self.subTest(bad_kls=bad_kls):
                with self.assertRaises(ValueError):
                    bench.check_kld_gate(bad_kls)
        for bad_limit in (float("nan"), float("inf"), -0.001, True):
            with self.subTest(bad_limit=bad_limit):
                with self.assertRaises(ValueError):
                    bench.check_kld_gate([0.0], limit=bad_limit)

        # Negative SwapTotal / SwapFree in /proc/meminfo must be rejected.
        bad_meminfo = self.paths["out"].with_name("bad_meminfo")
        bad_meminfo.write_text("SwapTotal: -4 kB\nSwapFree: 0 kB\n")
        with self.assertRaises(ValueError):
            bench.swap_used_kib(bad_meminfo)

        # Exceeding MALL_SAFE_CAP_MIB in an arm must be rejected.
        with patch.dict(bench.ARMS, {"bad-mall": ("L2_PF", "0", "2", {"L2_PF_MIB": "64"})}):
            with self.assertRaises(ValueError):
                bench.arm_env("bad-mall")


if __name__ == "__main__":
    unittest.main()
