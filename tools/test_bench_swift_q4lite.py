"""CPU-only checks; run python3 tools/test_bench_swift_q4lite.py."""
import array
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import bench_swift_q4lite as bench
else:
    import bench_swift_q4lite as bench


def gguf(tensors):
    data = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 0)
    for name, kind in tensors.items():
        data += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<IQQIQ", 2, 128, 4, kind, 0)
    if "per_layer_token_embd.weight" in tensors:
        return data + bytes(-len(data) % 32 + 4 * 136)
    return data


class SwiftFiles(unittest.TestCase):
    def test_r41_ple_verifier_ab_requires_native_route_and_real_bytes(self):
        arm = "swift-verify-ple-q8"
        a, b = bench.arm_env(arm)
        self.assertEqual(a.items() ^ b.items(),
                         {("STRATA_SWIFT_VERIFY_PLE_Q8", "0"), ("STRATA_SWIFT_VERIFY_PLE_Q8", "1")})
        self.assertEqual(a["STRATA_PLE_RAM_DECODE"], "0")
        self.assertEqual(a["STRATA_PLE_FUSED_WAIT_COPY"], "0")
        args = SimpleNamespace(arm=arm, binary="strata", pack="pack", native="swift",
                               ple="ple", tokens="ids", max_new=8, profile="profile")
        cmd = bench.command(args, "A")
        self.assertNotIn("--mtp", cmd)
        self.assertEqual(cmd[cmd.index("--mtp-max-t") + 1], "1")
        self.assertEqual(cmd[cmd.index("--pipeline-windows") + 1], "0")
        self.assertEqual(cmd[cmd.index("--ple-io") + 1], "direct")
        gpu = "strata generate: GPU 0: AMD Radeon RX 7800 XT (gfx1101)\n"
        active = "strata verify: Swift packed Q8_0 PLE active: 2176 bytes/token vs 8192 FP32\n"
        self.assertEqual(bench.measured_candidate_dispatch(arm, "B", gpu + active, 95324)["bytes_per_row"], 2176)
        self.assertEqual(bench.measured_candidate_dispatch(arm, "A", gpu, 95324)["bytes_per_row"], 8192)
        for invalid_side, log in (("B", gpu), ("A", gpu + active), ("B", active),
                                  ("B", gpu + active + active), ("B", gpu + active.replace("2176", "8192"))):
            with self.subTest(log=log), self.assertRaises(ValueError):
                bench.measured_candidate_dispatch(arm, invalid_side, log, 95324)

    def test_r41_df2_final_writes_requires_independent_selector_receipt(self):
        arm = "df2-final-writes"
        a, b = bench.arm_env(arm)
        self.assertEqual(a.items() ^ b.items(), {("STRATA_DF2_FINAL_WRITES", "0"), ("STRATA_DF2_FINAL_WRITES", "1")})
        self.assertEqual(a["STRATA_DF2_SELECTOR_REUSE"], "0")
        self.assertEqual(a["STRATA_DF2_CAUSAL_PREFIX"], "0")
        prefix = "strata dflash2: final writes "
        baseline, candidate = prefix + "mode=0 residual=1 planar=1", prefix + "mode=1 residual=0 planar=0"
        self.assertEqual(bench.df2_port_receipt(arm, baseline, "A", 4)["planar"], 1)
        self.assertEqual(bench.df2_port_receipt(arm, candidate, "B", 6)["residual"], 0)
        for bad in (baseline, "", candidate + "\n" + candidate, candidate.replace("planar=0", "planar=1")):
            with self.assertRaises(ValueError):
                bench.df2_port_receipt(arm, bad, "B", 6)

    def test_lm_kv_reuse_requires_fresh_two_chunk_staging_and_exact_page_counts(self):
        a, b = bench.arm_env("lm-kv-reuse")
        self.assertEqual(a.items() ^ b.items(),
                         {("STRATA_PF_LM_KV_REUSE", "0"), ("STRATA_PF_LM_KV_REUSE", "1")})
        marker = ("strata prefill: layer-major QSA steps reuse=0 layers=10 supers=1 chunks=2 "
                  "rows=32767 writes=20 bytes=5242720 cap=32768 vram=1\n")
        control = "strata prefill: layer-major KV reuse=0 copied_pages=40960 reused_pages=0 page_size=4"
        trial = "strata prefill: layer-major KV reuse=1 copied_pages=0 reused_pages=40960 page_size=4"
        self.assertEqual(bench.lm_kv_reuse_evidence(marker + control, "A", 32768),
                         bench.lm_kv_reuse_evidence(marker + trial, "B", 32768))
        for line in ("", trial.replace("40960", "40959"), control, trial + "\n" + trial,
                     trial + "\nstrata prefill: paged KV (unexpected)"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                bench.lm_kv_reuse_evidence(marker + line, "B", 32768)

    def test_gdn_bundle_and_wave8_require_the_full_eligible_schedule(self):
        sched = "strata prefill: KV comparison chunks=8192\n"
        for arm, width in (("gdn-conv-bundle", "8192"), ("lm-kv-reuse", "16384")):
            args = SimpleNamespace(arm=arm, binary="strata", pack="pack", native="swift",
                                   ple="ple", tokens="ids", max_new=8, profile="profile")
            cmd = bench.command(args, "A")
            self.assertEqual(cmd.count("--prefill"), 1)
            self.assertEqual(cmd[cmd.index("--prefill") + 1], width)
        for side, mode in (("A", 0), ("B", 1)):
            gdn = [f"strata prefill: gfx1101 GDN conv bundle once mode={mode} layer={l} "
                   "pos=0 rows=8192 HK=16 HV=32 H16=1 BF16=0"
                   for l in range(40) if l % 4 != 3]
            moe = [f"strata prefill: gfx1101 MoE route wave8 mode={mode} rows=8192 experts=256 topk=8"] * 40
            self.assertEqual(bench.gdn_bundle_evidence(sched + "\n".join(gdn), side, 8193)["layers"], 30)
            short_tail = (sched + "\n".join(gdn)).replace("8192", "8191")
            self.assertEqual(bench.gdn_bundle_evidence(short_tail, side, 8192)["layers"], 30)
            self.assertEqual(bench.moe_wave8_evidence(sched + "\n".join(moe), side, 8193)["layers"], 40)
            for fn, lines in ((bench.gdn_bundle_evidence, gdn), (bench.moe_wave8_evidence, moe)):
                for bad in (lines[:-1], lines + lines[:1], [line.replace("rows=8192", "rows=8191") for line in lines]):
                    with self.subTest(fn=fn.__name__), self.assertRaises(ValueError):
                        fn(sched + "\n".join(bad), side, 8193)

    def test_r26_wiring_requires_matched_positive_receipts(self):
        for arm, flag, mode in (("q6-head-wide", "RDNA3_Q6K_HEAD_WIDE", 1),
                                ("q6-head-wide-pair", "RDNA3_Q6K_HEAD_WIDE", 2),
                                ("mtp-compact-bind", "MTP_COMPACT_BIND", 1),
                                ("mtp-share-q81", "MTP_SHARE_Q81", 1)):
            with self.subTest(arm=arm):
                a, b = bench.arm_env(arm)
                self.assertEqual(a.items() ^ b.items(),
                                 {("STRATA_" + flag, "0"), ("STRATA_" + flag, str(mode))})
                args = SimpleNamespace(arm=arm, binary="strata", pack="pack", native="swift",
                                       ple="ple", tokens="ids", max_new=8, profile="profile",
                                       mtp="mtp", vocab="vocab")
                command = bench.command(args, "B")
                self.assertEqual(command[command.index("--mtp-max-t")+1], "1" if arm.startswith("q6-") else "3")
                self.assertEqual("--mtp" in command, arm.startswith("mtp-"))

        for arm, mode in (("q6-head-wide", 1), ("q6-head-wide-pair", 2)):
            valid = f"strata Q6 head wide: mode={mode} rows=248320 T=1"
            self.assertEqual(bench.r26_decode_evidence(arm, "B", valid)["rows"], 248320)
            for bogus in (valid.replace("mode=", "requested="), valid.replace("248320", "95324"),
                          valid.replace("T=1", "T=2"), valid.replace(f"mode={mode}", "mode=0"),
                          valid + "\nstrata Q6 head wide: mode=0 rows=248320 T=1",
                          valid + "\nstrata Q6 head wide: mode=3 rows=248320 T=1"):
                with self.assertRaises(ValueError):
                    bench.r26_decode_evidence(arm, "B", bogus)

        good = "strata mtp: compact bind mode=1 rows=95324 logits=1143888 borrowed_inverse=0"
        self.assertEqual(bench.r26_decode_evidence("mtp-compact-bind", "B", good)["logits"], 1143888)
        for bogus in (good.replace("1143888", "2979840"), good.replace("inverse=0", "inverse=1"),
                      good.replace("95324", "248320"), good + "\n" + good,
                      good + "\nstrata mtp: compact bind bad log"):
            with self.assertRaises(ValueError):
                bench.r26_decode_evidence("mtp-compact-bind", "B", bogus)
        qsa = "strata verify: QSA page Wave32 mode=1 dense=0 rows=1 layers=10"
        self.assertEqual(bench.r26_decode_evidence("qsa-page-wave", "B", qsa)["layers"], 10)
        for bogus in (qsa.replace("layers=10", "layers=9"), qsa.replace("dense=0", "dense=1"),
                      qsa + "\nstrata verify: QSA page Wave32 mode=unobserved rows=1 layers=0"):
            with self.assertRaises(ValueError):
                bench.r26_decode_evidence("qsa-page-wave", "B", bogus)

        baseline = good.replace("mode=1", "mode=0").replace("1143888", "2979840")
        self.assertEqual(bench.r26_decode_evidence("mtp-compact-bind", "A", baseline)["logits"], 2979840)

    def test_measured_candidate_arms_isolate_flags_and_prove_dispatch(self):
        cases = [
            ("fetch-rebase", "STRATA_FETCH_REBASE", "", "strata fetch rebase: gfx1101 staged expert tiles"),
            ("pf-draft-rows", "STRATA_PF_DRAFT_ROWS",
             "strata prefill: STRATA_PF_DRAFT_ROWS=0 rows=8191 batches=128",
             "strata prefill: STRATA_PF_DRAFT_ROWS=1 rows=8191 batches=128"),
            ("pf-draft-hc-view", "STRATA_PF_DRAFT_HC_VIEW",
             "strata prefill: STRATA_PF_DRAFT_HC_VIEW=0 rows=8191 batches=128",
             "strata prefill: STRATA_PF_DRAFT_HC_VIEW=1 rows=8191 batches=128"),
            ("mmvf-tile2", "STRATA_MMVF_TILE2", "", "strata mmvf tile2: 2048x256 T=1 gfx1101"),
            ("mmvf-index-kq", "STRATA_MMVF_INDEX_KQ", "", "strata mmvf index KQ: 2048x(128+512) T=3 gfx1101"),
            ("dense-t1-pair", "STRATA_FUSE_DENSE_T1",
             "", "strata dense T1: fused 2048x(8192+4096) gfx1101"),
            ("mtp-q4-ordered", "STRATA_MTP_Q4_ORDERED",
             "strata mtp: packed Wave32 fused projection rows=95324",
             "strata mtp: packed Wave32 ordered projection rows=95324"),
            ("h11p-iq3-wide", "STRATA_PF_H11P_IQ3_WIDE",
             "", "strata prefill: h11p IQ3 wide (65536 routed rows, gate/up 18, down 21)"),
        ]
        for arm, flag, off, on in cases:
            with self.subTest(arm=arm):
                a, b = bench.arm_env(arm)
                self.assertEqual((a[flag], b[flag]), ("0", "1"))
                self.assertEqual(a | {flag: "1"}, b)
                bench.measured_candidate_dispatch(arm, "A", off, 95324)
                self.assertTrue(bench.measured_candidate_dispatch(arm, "B", on, 95324))
                with self.assertRaises(ValueError):
                    bench.measured_candidate_dispatch(arm, "B", off, 95324)
                with self.assertRaises(ValueError):
                    bench.measured_candidate_dispatch(arm, "A", on, 95324)
        for invalid in (
            "strata prefill: h11p IQ3 wide (65536 routed rows, gate/up -1, down -1)",
            "strata prefill: h11p IQ3 wide (2048 routed rows, gate/up 18, down 21)",
        ):
            with self.assertRaises(ValueError):
                bench.measured_candidate_dispatch("h11p-iq3-wide", "B", invalid, 95324)

    def test_shelf_route_evidence(self):
        off = "prefill Shelf QSA dense: batches=0 rows=0"
        on = "prefill Shelf QSA dense: batches=30 rows=1920"
        self.assertEqual(bench.shelf_qsa_evidence(off, "A"), {"batches": 0, "rows": 0})
        self.assertEqual(bench.shelf_qsa_evidence(off + "\n" + on, "B"),
                         {"batches": 30, "rows": 1920})
        for invalid, side in (("", "A"), (off, "B"), (on, "A"),
                              ("prefill Shelf QSA dense: batches=33 rows=31", "B")):
            with self.assertRaises(ValueError):
                bench.shelf_qsa_evidence(invalid, side)
        for arm, flag in (("shelf-ngram", "NGRAM"), ("shelf-periodic", "PERIODIC"),
                          ("shelf-qsa-dense", "QSA_DENSE")):
            a, b = bench.arm_env(arm)
            self.assertEqual(dict((k, v) for k, v in b.items() if a.get(k) != v),
                             {"STRATA_SHELF_" + flag: "1"})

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
print('speculation  2 rounds of 5, drafts accepted 0 of 0 (0.000), 1.00 tokens per round')
print('resident RAM   1.00 GiB of experts in RAM, 0 exchanged with the VRAM tier, 0 blob reads from the file')
print('expert tiers   decode: RAM 2 blobs, files 0 blobs, 0.0 MB read from the files (0.00 MB/round, 0.0 ms/round of reading, 0.00 GB/s per reading thread); prompt copies 127.5 MB')
print('prefill expert file bytes: 0')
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
        p["profile"].write_bytes(struct.pack("<4s5IHH", b"STRP", 1, 40, 256, 1, 1, 0, 0))
        for file in (pack / "dense.bin", pack / "experts.bin", mtp / "experts.bin",
                     mtp / "dense.bin", mtp / "dense.txt"):
            file.write_bytes(b"x")
        (mtp / "experts.txt").write_text("format native\ngu_type 2\nd_type 2\n")
        (pack / "index.txt").write_text("output.weight 0 0 0 0 0 0 1024 4 0 8 0 32\n")
        index = "".join(f"{i} 18 18 0 1 0 0 0\n" for i in range(40))
        (pack / "native_experts.txt").write_text(index)
        def sha(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()

        (pack / "conversions.json").write_text(json.dumps({
            "source_sha256": [sha(p["native"])], "dense_sha256": sha(pack / "dense.bin"),
            "index_sha256": sha(pack / "index.txt"),
            "compat_bf16": True, "source_shards": [{"name": p["native"].name, "size": p["native"].stat().st_size}],
        }))
        (pack / "experts.bin.src.json").write_text(json.dumps({
            "schema": 2, "bytes": 1, "shards": [{"name": p["native"].name, "size": p["native"].stat().st_size}],
            "source_sha256": [sha(p["native"])], "experts_sha256": sha(pack / "experts.bin"),
            "native_experts_sha256": hashlib.sha256(index.encode()).hexdigest(),
        }))
        self.args = [arg for k, v in p.items() for arg in ("--" + k, str(v))]
        self.args.extend(["--arm", "commit-split", "--max-new", "2"])


class SwiftBench(SwiftFiles):
    def test_r34_swift_lm_prefill_strictly_matches_all_layers_and_bytes(self):
        gpu = "strata generate: GPU 0: AMD Radeon RX 7800 XT (gfx1101)\n"
        summary = ("strata prefill: layer-major (layers 0..40): 8192 tokens in "
                   "1 super-chunk(s) of up to 32768 (R in VRAM, 500 MiB VRAM free before), ...\n")
        for arm in ('pf-swift-lm-id8', 'pf-swift-lm-gate'):
            for side, mode in (('A', 0), ('B', 1)):
                if arm.endswith('id8'):
                    lines = [f"strata prefill: Swift ID8 mode={mode} path=lm layer={i} rows=8192 bytes={65536*(1 if mode else 4)}"
                             for i in range(40)]
                else:
                    lines = [f"strata prefill: Swift LM gate mode={mode} layer={i} pos=0 rows=8192" for i in range(40)]
                read = lambda rows, s=summary: bench.swift_lm_evidence(gpu+s+"\n".join(rows), arm, side, 8193)
                result = read(lines)
                self.assertEqual(result["rows"], 8192)
                self.assertEqual(result["layers"], 40)
                invalid = [lines[1:], lines[1:] + lines[1:2], lines+[lines[1]],
                           [lines[0].replace("rows=8192", "rows=8191"), *lines[1:]]]
                if arm.endswith("id8"):
                    invalid.append([lines[0].replace("path=lm", "path=fused"), *lines[1:]])
                    invalid.append([lines[0].replace(str(65536*(1 if mode else 4)), "65535"), *lines[1:]])
                for bad in invalid:
                    with self.assertRaises(ValueError):
                        read(bad)
                with self.assertRaises(ValueError):
                    read(lines, summary.replace("1 super-chunk", "2 super-chunk"))
                with self.assertRaises(ValueError):
                    read(lines, summary.replace("R in VRAM", "R in pinned RAM"))

    def test_r34_swift_lm_dry_run_fixes_full_eight_k_plan(self):
        options, _ = self.setup_inplace(95324)
        self.paths["tokens"].write_text("1 " * 8193)
        argv = self.args + list(options) + ["--expert-cache-slots", "40", "--decode-wall-receipt", "--dry-run", "--max-new", "8"]
        for arm, flag in bench.SWIFT_LM_ARMS.items():
            plan, _ = bench.run(bench.parse_args(argv + ["--arm", arm]))
            self.assertEqual(plan["env"]["A"] | {"STRATA_" + flag: "1"}, plan["env"]["B"])
            self.assertEqual(plan["commands"]["A"], plan["commands"]["B"])
            self.assertEqual(plan["env"]["B"]["STRATA_PREFILL_LM_TOKENS"], "8192")
            cmd = plan["commands"]["A"]
            self.assertEqual(cmd[cmd.index("--prefill")+1], "8192")
            self.assertIn("--no-prefill-borrow", cmd)
        self.paths["tokens"].write_text("1 " * 8192)
        with self.assertRaisesRegex(ValueError, "8192-row"):
            bench.run(bench.parse_args(argv + ["--arm", "pf-swift-lm-gate"]))

    def test_r34_mtp_packet_exact_words_and_schedule(self):
        gpu = "strata generate: GPU 0: AMD Radeon RX 7800 XT (gfx1101)\n"
        def evidence(mode, mapped, rows, words):
            return f"strata mtp: prefill packet mode={mode} mapped={mapped} rows={rows} words={words}\n"
        for arm, mapped in (("mtp-prefill-packet-mapped", 1), ("mtp-prefill-packet-e4", 0)):
            env_a, env_b = bench.arm_env(arm)
            self.assertEqual(env_a | {"STRATA_MTP_PREFILL_PACKET":"1"}, env_b)
            self.assertEqual(env_a["STRATA_MTP_PREFILL_SYNC"], str(mapped))
            read = lambda side, logs: bench.mtp_prefill_packet_evidence(gpu + logs, side, mapped, 8193)
            baseline = read("A", evidence(0, mapped, 8192, 172032))
            winner = read("B", evidence(1, mapped, 8192, 13654))
            bench.candidate_pair(arm, dict(mtp_prefill_packet=baseline, speculation={}, accepted_per_round=[], draft_sources={}),
                                dict(mtp_prefill_packet=winner, speculation={}, accepted_per_round=[], draft_sources={}))
            for invalid in ("", evidence(0, mapped, 8192, 172032), evidence(1, 1-mapped, 8192, 13654),
                            evidence(1, mapped, 8191, 13653), evidence(1, mapped, 8192, 13653),
                            evidence(1, mapped, 8192, 13654)*2):
                with self.subTest(arm=arm, logs=invalid), self.assertRaises(ValueError):
                    read("B", invalid)
            self.assertEqual(read("B", evidence(1, mapped, 8192, 13654))["words"], 13654)

    def test_r34_mtp_prefill_packet_is_an_isolated_native_dry_run(self):
        options, _ = self.setup_inplace(95324)
        self.paths["tokens"].write_text("1 " * 8193)
        argv = self.args + list(options) + ["--arm","mtp-prefill-packet-e4", "--expert-cache-slots","40",
                                                       "--decode-wall-receipt", "--dry-run", "--max-new","8"]
        plan, _ = bench.run(bench.parse_args(argv))
        self.assertEqual(plan["commands"]["A"], plan["commands"]["B"])
        cmd = plan["commands"]["A"]
        for flag, value in (("--mtp-max-t","3"),("--lookup-max-t","0"),("--suffix-draft","0"),
                            ("--adapt-swaps","0"),("--pipeline-windows","0"),("--prefill","8192")):
            self.assertEqual(cmd[cmd.index(flag)+1], value)
        with self.assertRaisesRegex(ValueError, "nonpaged"):
            bench.run(bench.parse_args(argv + ["--kv-resident","4096"]))

    def test_r34_dflash_context_exact_grid_coverage_not_mode_echo(self):
        a, b = bench.arm_env("df2-context-grid")
        self.assertEqual(a | {"STRATA_DF2_CONTEXT_GRID":"1"}, b)
        self.assertEqual(a["STRATA_DF2_CONTEXT_TAIL"], "0")
        self.assertEqual(a["STRATA_DF2_RING_LOG"], "0")
        prefix = "strata dflash2: context grid "
        good = prefix + "mode=1 rows=2046 fc=32 kv=160 fused_pos=32 omitted_iota=0"
        zero = prefix + "mode=0 rows=2046 fc=0 kv=0 fused_pos=0 omitted_iota=0"
        read = lambda side, log: bench.df2_context_grid_evidence(log, side, 8193)
        self.assertEqual(read("A", zero)["rows"], read("B", good)["rows"])
        for bad in ("", good + "\n" + good, good.replace("fc=32","fc=31"),
                    good.replace("kv=160","kv=155"), good.replace("fused_pos=32","fused_pos=31"),
                    good.replace("omitted_iota=0","omitted_iota=1"), good.replace("rows=2046","rows=2047")):
            with self.subTest(log=bad), self.assertRaises(ValueError):
                read("B", bad)
        self.assertEqual(bench.df2_context_grid_evidence(prefix + "mode=1 rows=1024 fc=16 kv=80 fused_pos=16 omitted_iota=0",
                                                       "B", 1025)["rows"], 1024)
        self.assertTrue(bench.df2_context_grid_evidence(prefix + "mode=1 rows=1025 fc=16 kv=80 fused_pos=17 omitted_iota=0",
                                                       "B", 1026)["small_tail_fallback"])

    def test_r34_dflash_context_rejects_unmatched_pack_even_if_receipted(self):
        argv, df2 = self.df2_prefix_args()
        self.paths["tokens"].write_text("1 " * 1025)
        args = bench.parse_args(argv + ["--arm","df2-context-grid","--df2-cap","4","--dry-run"])
        with self.assertRaisesRegex(ValueError, "5-layer Swift"):
            bench.run(args)
        df2.write_bytes(self.df2_prefix_pack(layers=5))
        manifest = json.loads(args.inplace_receipt.read_text())
        manifest["inputs_sha256"][df2.name] = bench.sha(df2)
        args.inplace_receipt.write_text(json.dumps(manifest))
        report, _ = bench.run(args)
        self.assertEqual(report["commands"]["A"], report["commands"]["B"])
        self.assertEqual(report["env"]["A"] | {"STRATA_DF2_CONTEXT_GRID": "1"}, report["env"]["B"])

    def test_relative_benchmark_executable_uses_the_validated_cwd_file(self):
        args = bench.parse_args(self.args + ["--binary", "./strata"])
        self.assertEqual(bench.command(args, "A")[0], str(Path("strata").absolute()))

    def test_draft_projection_rechecks_replacement_and_vocabulary(self):
        path = self.paths["vocab"]
        cache = {}
        def count(n):
            return bench.cached_projection(("draft", n), path, bench.input_stamp(path), cache,
                                           lambda: bench.draft_count(path, n))
        self.assertEqual(count(4), 4)
        with self.assertRaises(ValueError):
            count(3)
        other = path.with_name("changed-vocab")
        other.write_bytes(path.read_bytes())
        other.replace(path)
        with self.assertRaises(ValueError):
            count(4)

    def test_uniform_cache_budget_is_separate_from_actual_layer_slots(self):
        args = bench.parse_args(self.args + ["--arm", "gdn-conv-bundle",
                                            "--uniform-slot-budget", "5400", "--expert-cache-slots", "6160"])
        for side in "AB":
            cmd = bench.command(args, side)
            self.assertEqual(cmd[cmd.index("--expert-cache") + 1], "5400")
        self.assertEqual(args.expert_cache_slots, 6160)
        args.expert_cache_slots = None
        with self.assertRaisesRegex(ValueError, "uniform slot budget"):
            bench.validate(args)


    def test_compact_stdout_verifies_before_receipt_and_rejects_duplicates(self):
        prefix = "start\n"
        suffix = "output  : 8 9\n"
        good = "prompt  : 1 2 3\n"
        receipt = "prompt receipt: 3 IDs sha256=fixed"
        out = io.StringIO()
        text = bench.compact_prompt_log(io.StringIO(prefix + good + suffix), out, [1, 2, 3], receipt)
        self.assertEqual(text, prefix + receipt + "\n" + suffix)
        self.assertEqual(out.getvalue(), text)
        for echoed in ("", good + good, "prompt : 1 2\n", "prompt : 1 2 3 4\n",
                       "prompt : 1 2 x\n", "prompt : 1 8 3\n", "prompt :\n"):
            with self.subTest(echoed=echoed):
                out = io.StringIO()
                with self.assertRaisesRegex(ValueError, "prompt changed"):
                    bench.compact_prompt_log(io.StringIO(prefix + echoed + suffix), out, [1, 2, 3], receipt)
                self.assertNotIn(receipt, out.getvalue())
                self.assertNotIn("prompt :", out.getvalue())
                self.assertTrue(out.getvalue().endswith(suffix))
        out = io.StringIO()
        bench.compact_prompt_log(io.StringIO(good), out, [1, 2, 3], receipt, verify=False)
        self.assertEqual(out.getvalue(), "prompt echo omitted (not yet verified)\n")

    def test_prompt_receipt_fast_path_reuses_canonical_chunks_and_keeps_legacy_validation(self):
        ids = list(range(8700))
        raw = " ".join(map(str, ids))
        digest, echo = bench.prompt_identity(ids, keep_echo=True)
        self.assertEqual(digest, hashlib.sha256(raw.encode("ascii")).hexdigest())
        self.assertGreater(len(echo), 1)
        line = "prompt  : " + raw + "\n"
        out = io.StringIO()
        with patch.object(bench, "prompt_echo_matches", side_effect=AssertionError("no ID reparsing")):
            self.assertIn("verified", bench.compact_prompt_log(io.StringIO(line), out, ids, "verified", echo=echo))
        for line in ("prompt :\t+" + raw + " \n", "prompt : " + raw + "\r\n"):
            self.assertIn("verified", bench.compact_prompt_log(io.StringIO(line), io.StringIO(), ids, "verified", echo=echo))
        for bad in (raw + " 7", raw.replace("4095 4096", "4095 4097"), raw[:-1]):
            with self.assertRaisesRegex(ValueError, "prompt changed"):
                bench.compact_prompt_log(io.StringIO("prompt  : " + bad + "\n"), io.StringIO(), ids, "verified", echo=echo)
        self.assertEqual(bench.prompt_identity(ids), (digest, ()))

    def test_prompt_digest_is_canonical_across_batch_boundaries(self):
        ids = list(range(20001))
        self.assertEqual(bench.prompt_digest(ids), hashlib.sha256(" ".join(map(str, ids)).encode("ascii")).hexdigest())
        self.assertEqual(bench.prompt_digest([]), hashlib.sha256(b"").hexdigest())

    def test_suite_prompt_cache_rechecks_input_identity_and_each_budget(self):
        path = self.paths["profile"].with_name("cache-check.ids")
        path.write_text("1,2,3")
        stamp, cache = bench.input_stamp(path), {}
        prompt = bench.read_prompt(path, 4, 2, 5, stamp=stamp, cache=cache)
        self.assertEqual(prompt, [1, 2, 3])
        with patch.object(Path, "read_text", side_effect=AssertionError("reparsed pinned IDs")):
            self.assertIs(bench.read_prompt(path, 4, 3, 6, stamp=stamp, cache=cache), prompt)
            with self.assertRaisesRegex(ValueError, "generation/context"):
                bench.read_prompt(path, 4, 3, 5, stamp=stamp, cache=cache)
        path.write_text("2,2,3")
        for observed in (stamp, bench.input_stamp(path)):
            with self.assertRaisesRegex(ValueError, "input changed"):
                bench.read_prompt(path, 4, 3, 6, stamp=observed, cache=cache)

    def test_mmvf_tile2_plain_without_drafter_or_t3_dispatch(self):
        arm = "mmvf-tile2-plain"
        self.assertEqual(self.run_bench("--dry-run", "--arm", arm), 0, self.stderr.getvalue())
        plan = json.loads(self.stdout.getvalue())
        for cmd in plan["commands"].values():
            self.assertNotIn("--mtp", cmd)
            self.assertNotIn("--mtp-draft-vocab", cmd)
            for flag, value in (("--spec", "5"), ("--mtp-max-t", "1"),
                                ("--suffix-draft", "0"), ("--lookup-max-t", "0")):
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
        valid = "strata mmvf tile2: 2048x256 T=1 gfx1101"
        self.assertEqual(bench.measured_candidate_dispatch(arm, "B", valid, 4), [1])
        with self.assertRaises(ValueError):
            bench.measured_candidate_dispatch(arm, "B", valid.replace("T=1", "T=3"), 4)

    def test_r7_dispatch_requires_active_work_and_unique_shapes(self):
        for env in bench.arm_env("mmvf-index-kq"):
            self.assertEqual(env["STRATA_VERIFY_QSA_DENSE"], "0")
            self.assertEqual(env["STRATA_DEC_BATCH"], "1")
        marker = "strata mmvf tile2: 2048x256 T=1 gfx1101"
        both = marker + "\n" + marker.replace("T=1", "T=3")
        self.assertEqual(bench.measured_candidate_dispatch("mmvf-tile2", "B", both, 95324), [1, 3])
        for arm, bad in (("mmvf-tile2", marker + "\n" + marker),
                         ("mmvf-tile2", marker.replace("T=1", "T=2")),
                         ("pf-draft-hc-view", "strata prefill: STRATA_PF_DRAFT_ROWS=1 rows=64 batches=1"),
                         ("pf-draft-hc-view", "strata prefill: STRATA_PF_DRAFT_HC_VIEW=1 rows=64 batches=2"),
                         ("pf-draft-rows", "strata prefill: STRATA_PF_DRAFT_ROWS=1 rows=0 batches=1"),
                         ("pf-draft-rows", "strata prefill: STRATA_PF_DRAFT_ROWS=1 rows=64 batches=2"),
                         ("fetch-rebase", "strata fetch rebase: configured")):
            with self.assertRaises(ValueError):
                bench.measured_candidate_dispatch(arm, "B", bad, 95324)
        chunks = ("strata prefill: STRATA_PF_DRAFT_ROWS=0 rows=8192 batches=32\n"
                  "strata prefill: STRATA_PF_DRAFT_ROWS=0 rows=4096 batches=16")
        self.assertEqual(bench.measured_candidate_dispatch("pf-draft-rows", "A", chunks, 95324),
                         [[8192, 32], [4096, 16]])
        with self.assertRaisesRegex(ValueError, "draft row"):
            bench.candidate_pair("pf-draft-rows", dict(measured_candidate_dispatch=[[8192, 32]]),
                                 dict(measured_candidate_dispatch=[[8192, 31]]))
        with self.assertRaisesRegex(ValueError, "draft row"):
            bench.candidate_pair("pf-draft-hc-view", dict(measured_candidate_dispatch=[[8192, 32]]),
                                 dict(measured_candidate_dispatch=[[8191, 32]]))
        rank = "qsa topk: gfx1101 wave-rank register<11> selected stride=10242"
        for fallback in ("qsa topk: gfx1101 compact register<11> selected stride=10242",
                         "qsa topk: gfx1101 wide mask replay decode stride=10242"):
            with self.assertRaises(ValueError):
                bench.check_qsa_dispatch(rank + "\n" + fallback, "qsa-wave-rank", "B", 40960)
        line = "pcie experts   2.20 distinct experts per layer read over PCIe (share 256/256 of the misses)"
        self.assertEqual(bench.pcie_fetch_rate(line), 2.2)
        self.assertEqual(bench.pcie_fetch_rate(line.replace("2.20", "0.00"), timed=False), 0.0)
        for bad in (line.replace("2.20", "0.00"), line.replace("256/256", "128/256"), line + "\n" + line):
            with self.assertRaises(ValueError):
                bench.pcie_fetch_rate(bad)
        args = bench.parse_args(self.args + ["--arm", "fetch-rebase"])
        for side in "AB":
            cmd = bench.command(args, side)
            self.assertEqual(cmd[cmd.index("--pcie-frac") + 1], "1")

    def test_fixed_mtp_pair_requires_published_ids_and_equal_rounds(self):
        arm = "mtp-round-chain"
        a, b = bench.arm_env(arm)
        self.assertEqual(a["STRATA_MTP_DIRECT_ROWS"], "1")
        self.assertEqual(a["STRATA_MTP_ROUND_CHAIN"], "0")
        self.assertEqual(b, a | {"STRATA_MTP_ROUND_CHAIN": "1"})
        direct = "strata mtp: direct residual rows"
        done = "strata mtp: fixed pair published drafts=2 graphs=1"
        good = direct + "\n" + done
        bench.measured_candidate_dispatch(arm, "A", direct, 95324)
        self.assertTrue(bench.measured_candidate_dispatch(arm, "B", good, 95324))
        for side, diag in (("A", good), ("A", ""), ("B", direct), ("B", done),
                           ("B", good + "\n" + done), ("B", good.replace("graphs=1", "graphs=2")),
                           ("B", good.replace("published", "captured"))):
            with self.assertRaises(ValueError):
                bench.measured_candidate_dispatch(arm, side, diag, 95324)
        hist = dict(speculation={"rounds": 8}, accepted_per_round=[7, 1, 0], draft_sources={})
        bench.candidate_pair(arm, hist, hist)
        with self.assertRaises(ValueError):
            bench.candidate_pair(arm, hist, dict(hist, accepted_per_round=[6, 2, 0]))
        args, _ = self.setup_inplace(95324)
        self.assertEqual(self.run_bench(*args, "--dry-run", "--arm", arm,
                                        "--max-new", "8", "--session3-controls"), 0, self.stderr.getvalue())
        for cmd in json.loads(self.stdout.getvalue())["commands"].values():
            for flag, value in (("--lookup-max-t", "0"), ("--suffix-draft", "0"),
                                ("--mtp-max-t", "3"), ("--spec", "3")):
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
            self.assertNotIn("--mtp-q4", cmd)

    def test_q6_head_reduce_requires_actual_full_head_dispatch(self):
        arm = "q6-head-reduce"
        marker = "strata Q6 head reduce: gfx1101 2048x248320 T=1 rows=32"
        env_a, env_b = bench.arm_env(arm)
        self.assertEqual(env_b, env_a | {"STRATA_Q6_HEAD_REDUCE": "1"})
        self.assertFalse(bench.measured_candidate_dispatch(arm, "A", "", 95324))
        self.assertTrue(bench.measured_candidate_dispatch(arm, "B", marker, 95324))
        for side, diag in (("A",marker), ("B",""), ("B",marker + "\n" + marker),
                           ("B",marker.replace("rows=32","rows=16")),
                           ("B",marker.replace("248320","95324"))):
            with self.assertRaises(ValueError):
                bench.measured_candidate_dispatch(arm, side, diag, 95324)
        opts, _ = self.setup_inplace(95324)
        self.assertEqual(self.run_bench(*opts, "--dry-run", "--arm", arm), 0, self.stderr.getvalue())
        plan = json.loads(self.stdout.getvalue())
        self.assertEqual(plan["commands"]["A"], plan["commands"]["B"])
        for cmd in plan["commands"].values():
            self.assertNotIn("--mtp", cmd)
            self.assertEqual(cmd[cmd.index("--mtp-max-t") + 1], "1")

    def test_q6_layout_reduction_compares_only_matching_complete_reducers(self):
        prefix = "strata Q6 head reduce: gfx1101 2048x248320 T=1 rows="
        markers = [prefix + "32", prefix + "32 layout=1", prefix + "160 layout=2", prefix + "160 layout=3", prefix + "160 layout=4"]
        for mode, arm in enumerate(("q6-reduce-wide", "q6-reduce-compact", "q6-reduce-bias", "q6-reduce-permlane"), start=1):
            a, b = bench.arm_env(arm)
            self.assertEqual(a["STRATA_Q6_HEAD_REDUCE"], "1")
            self.assertEqual(a["STRATA_Q6_HEAD_REDUCE_LAYOUT"], str(mode - 1))
            self.assertEqual(b, a | {"STRATA_Q6_HEAD_REDUCE_LAYOUT": str(mode)})
            self.assertIn(arm, bench.PLAIN_ONLY_ARMS)
            for side, index in (("A", mode - 1), ("B", mode)):
                self.assertTrue(bench.measured_candidate_dispatch(arm, side, markers[index], 95324))
                for line in ("", markers[index] + "\n" + markers[index], markers[index].replace("248320", "95324"),
                             *(m for j, m in enumerate(markers) if index != j)):
                    with self.assertRaises(ValueError):
                        bench.measured_candidate_dispatch(arm, side, line, 95324)

    def test_compact_prefill_requires_matched_stock_upmix_and_full_direct_coverage(self):
        prefix = ("strata HC Up compact Q8: prepared 80 matrices, omitted 335544320 canonical bytes, "
                  "resident 178257920 bytes, prefill view 4194304 bytes\n"
                  "strata HC Up exact Q8: gfx1101 2048x256 T=1\n"
                  "strata prefill: KV comparison chunks=16384,16383\n")
        restore = "strata HC Up compact Q8: prefill BF16 restore\n"
        a = prefix + restore + "strata prefill: compact Upmix mode=0 matrices=160 rows=2621360 restored=160 stock=160 direct=0"
        b = prefix + "strata prefill: compact Upmix mode=1 matrices=160 rows=2621360 restored=0 stock=0 direct=160"
        self.assertEqual(bench.compact_prefill_upmix(a, "A", 32768), bench.compact_prefill_upmix(b, "B", 32768))
        for bad in (b + "\n" + restore, b.replace("stock=0 direct=160", "stock=1 direct=159"),
                    b.replace("restored=0", "restored=1"), b.replace("matrices=160", "matrices=80"),
                    b.replace("16384,16383", "16384,16382"), b.replace("mode=1", "mode=0")):
            with self.assertRaises(ValueError):
                bench.compact_prefill_upmix(bad, "B", 32768)
        with self.assertRaises(ValueError):
            bench.compact_prefill_upmix(a.replace("stock=160", "stock=159"), "A", 32768)

    def test_qsa_score_stripe_declines_malformed_or_partial_dispatch(self):
        line = "qsa prefill: exact 4x128 score stripe arch=gfx1101 rows=193 active=8192 pitch=8193"
        self.assertEqual(bench.stripe_qsa_evidence(line, "B")["active"], 8192)
        self.assertIsNone(bench.stripe_qsa_evidence("", "A"))
        for bad in (line.replace("193", "31", 1), line.replace("active=8192", "active=1024"),
                    line.replace("pitch=8193", "pitch=8191"), line.replace("gfx1101", "gfx1201"), line + "\n" + line):
            with self.assertRaises(ValueError):
                bench.stripe_qsa_evidence(bad, "B")
        with self.assertRaises(ValueError):
            bench.stripe_qsa_evidence(line, "A")

    def test_qsa_query_suffix_proves_all_layers_and_actual_chunk(self):
        p = "strata prefill: QSA query suffix "
        sched = "strata prefill: KV comparison chunks=8192,8192,8192,8191"
        def receipt(side):
            mode = int(side == "B")
            return [p + f"mode={mode} layer={layer} pos=0 rows=8192 dead=2048 "
                        f"skipped={2048*mode} projected={8192-2048*mode}" for layer in range(10)]

        a, b = receipt("A"), receipt("B")
        b_text = "\n".join([sched, *b])
        expected = dict(chunks=[8192, 8192, 8192, 8191], dense_rows=2048, layers=10)
        self.assertEqual(bench.qsa_query_suffix_evidence("\n".join([sched, *a]), "A", 32768), expected)
        self.assertEqual(bench.qsa_query_suffix_evidence(b_text, "B", 32768), expected)
        for bad in (b_text.replace("skipped=2048", "skipped=0", 1),
                    b_text.replace("mode=1", "mode=0", 1),
                    b_text.replace("layer=8", "layer=7"),
                    b_text.replace("pos=0", "pos=8192", 1),
                    b_text.replace("rows=8192", "rows=8191", 1),
                    b_text.replace("dead=2048", "dead=2051"),
                    b_text.replace("projected=6144", "projected=6150"),
                    b_text.replace(sched, sched.replace("8192,8192", "8191,8193", 1)),
                    b_text + "\n" + b[0], "\n".join([sched, *b[1:]])):
            with self.subTest(diag=bad.splitlines()[1]):
                with self.assertRaises(ValueError):
                    bench.qsa_query_suffix_evidence(bad, "B", 32768)
        self.assertRaises(ValueError, bench.qsa_query_suffix_evidence, b_text, "A", 32768)

        env_a, env_b = bench.arm_env("qsa-query-suffix")
        self.assertEqual(env_b, env_a | {"STRATA_PF_QSA_QUERY_SUFFIX": "1"})
        self.assertEqual(env_a["STRATA_PF_QSA_QUERY_SUFFIX"], "0")
        self.assertEqual(env_a["STRATA_QSA_SEL_BATCH"], "256")
        self.assertEqual(env_a["STRATA_WMMA_BF16"], "1")
        self.assertEqual(env_a["STRATA_SHELF_QSA_DENSE"], "1")
        self.assertIn("qsa-query-suffix", bench.PLAIN_ONLY_ARMS)

    def test_terminal_prefill_requires_full_kv_but_no_candidate_queries_or_experts(self):
        prefix = "strata prefill: QSA terminal state "
        def receipt(mode, pos, rows):
            live = rows if mode == 0 else 0
            return (prefix + f"mode={mode} layer=39 pos={pos} rows={rows} kv={rows} "
                             f"indexer={rows} query={live} moe={live}")
        base = "strata prefill: KV comparison chunks=16384,16383\n"
        a = base + "\n".join((receipt(0, 0, 16384), receipt(0, 16384, 16383)))
        b = base + "\n".join((receipt(1, 0, 16384), receipt(1, 16384, 16383)))
        need = dict(chunks=[16384, 16383], layer=39)
        check = bench.qsa_terminal_state_evidence
        self.assertEqual(check(a, "A", 32768), need)
        self.assertEqual(check(b, "B", 32768), need)
        for bad in (b.replace("kv=16383", "kv=16382"), b.replace("indexer=16384", "indexer=16385"),
                    b.replace("query=0", "query=1", 1), b.replace("moe=0", "moe=1", 1),
                    b.replace("layer=39", "layer=38", 1), b.replace("pos=16384", "pos=16383"),
                    b + "\n" + receipt(1, 0, 16384), b.splitlines()[0], "\n".join(b.splitlines()[:2])):
            with self.assertRaises(ValueError):
                check(bad, "B", 32768)
        self.assertRaises(ValueError, check, b, "A", 32768)
        self.assertIn("qsa-terminal-state", bench.PLAIN_ONLY_ARMS)

    def test_terminal_verify_commit_is_only_the_actual_last_multitoken_window(self):
        prefix = "strata generate: terminal verify commit "
        a = prefix + "mode=0 reason=budget rows=3 keep=3 before=62 emitted=2"
        b = a.replace("mode=0", "mode=1")
        totals = dict(width=3, rounds=30, drafts=56)
        check = bench.terminal_verify_commit_evidence
        self.assertEqual(check(a, "A", 64, totals), check(b, "B", 64, totals))
        for bad in ("", b + "\n" + b, b.replace("rows=3", "rows=1"),
                    b.replace("keep=3", "keep=1"), b.replace("before=62", "before=61"),
                    b.replace("emitted=2", "emitted=0"), b.replace("reason=budget", "reason=eos")):
            with self.assertRaises(ValueError):
                check(bad, "B", 64, totals)
        self.assertRaises(ValueError, check, b, "A", 64, totals)
        self.assertEqual(check(b.replace("budget", "eos"), "B", 64, totals, allow_eos=True)["reason"], "eos")
        arm = "terminal-verify-commit"
        ea, eb = bench.arm_env(arm)
        self.assertEqual(eb, ea | {"STRATA_TERMINAL_VERIFY_COMMIT": "1"})
        p = {"speculation": totals, "accepted_per_round": [1, 2, 27], "draft_sources": {}}
        m = p | {"terminal_verify_commit": check(b, "B", 64, totals)}
        bench.candidate_pair(arm, m, m)
        with self.assertRaises(ValueError):
            bench.candidate_pair(arm, m, m | {"terminal_verify_commit": m["terminal_verify_commit"] | {"keep": 2}})

    def test_hc_fold_once_requires_a_complete_true_t1_window(self):
        arm = "hc-fold-once"
        tag = "strata HC fold once: gfx1101 2048x256 T=1 layers=40 halves=80"
        dispatch = lambda side, diag: bench.measured_candidate_dispatch(arm, side, diag, 95324)
        self.assertFalse(dispatch("A", ""))
        self.assertTrue(dispatch("B", tag))
        for side, diag in (("A", tag), ("B", ""), ("B", tag.replace("T=1", "T=3")),
                           ("B", tag.replace("halves=80", "halves=79")), ("B", tag + "\n" + tag)):
            with self.assertRaises(ValueError):
                dispatch(side, diag)
        a, b = bench.arm_env(arm)
        self.assertEqual(b, a | {"STRATA_RDNA_GR_FOLD_ONCE": "1"})
        self.assertEqual(a["STRATA_RDNA_GR_FOLD_ONCE"], "0")
        self.assertEqual(a["STRATA_HC_EXACT_FP16"], "0")
        self.assertIn(arm, bench.PLAIN_ONLY_ARMS)

    def test_hc_fold_multi_requires_a_successfully_executed_t3(self):
        arm = "hc-fold-multi"
        tag = "strata HC fold multi: gfx1101 2048x256 T=3 layers=40 halves=80"
        t2 = tag.replace("T=3", "T=2")
        dispatch = lambda side, diag: bench.measured_candidate_dispatch(arm, side, diag, 95324)
        self.assertEqual(dispatch("A", ""), [])
        self.assertEqual(dispatch("B", tag), [3])
        self.assertEqual(dispatch("B", t2 + "\n" + tag), [2, 3])
        for side, diag in (("A", tag), ("B", t2), ("B", tag.replace("T=3", "T=1")),
                           ("B", tag.replace("halves=80", "halves=79")), ("B", tag + "\n" + tag)):
            with self.assertRaises(ValueError):
                dispatch(side, diag)
        a, b = bench.arm_env(arm)
        self.assertEqual(b, a | {"STRATA_RDNA_GR_FOLD_MULTI": "1"})
        self.assertEqual(a["STRATA_RDNA_GR_FOLD_ONCE"], "0")
        self.assertIn(arm, bench.ISOLATED_MTP_ARMS)

    def test_gdn_gram_once_needs_every_matching_fp16_layer_and_chunk(self):
        def rows(mode):
            return [f"strata prefill: gfx1101 GDN Gram once mode={mode} layer={l} pos={pos} "
                    f"rows={n} HK=16 HV=32 H16=1 BF16=0"
                    for pos, n in ((0, 8192), (8192, 8191))
                    for l in range(40) if l % 4 != 3]
        a, b = rows(0), rows(1)
        schedule = "strata prefill: KV comparison chunks=8192,8191\n"
        verify = lambda side, log: bench.gdn_gram_once_evidence(schedule + "\n".join(log), side, 16384)
        self.assertEqual(verify("A", a), verify("B", b))
        for bad in (b[:-1], b + [b[0]], [b[0].replace("layer=0", "layer=3"), *b[1:]],
                    [b[0].replace("BF16=0", "BF16=1"), *b[1:]],
                    [b[0].replace("rows=8192", "rows=8191"), *b[1:]]):
            with self.assertRaises(ValueError):
                verify("B", bad)
        self.assertRaises(ValueError, verify, "A", b)

    def test_gdn_decay_once_cannot_credit_gram_or_non_h16(self):
        def rows(mode):
            return [f"strata prefill: gfx1101 GDN decay once mode={mode} layer={layer} pos=0 "
                    "rows=8191 HK=16 HV=32 H16=1 BF16=0"
                    for layer in range(40) if layer % 4 != 3]
        text = "strata prefill: KV comparison chunks=8191\n"
        read = lambda side, lines: bench.gdn_decay_once_evidence(text + "\n".join(lines), side, 8192)
        a, b = read("A", rows(0)), read("B", rows(1))
        self.assertEqual(a, b)
        for cases in (rows(1)[:-1], [x.replace("decay", "Gram") for x in rows(1)],
                      [x.replace("BF16=0", "BF16=1") for x in rows(1)]):
            with self.assertRaises(ValueError):
                read("B", cases)
        ea, eb = bench.arm_env("gdn-decay-once")
        self.assertEqual(eb, ea | {"STRATA_PF_GDN_DECAY_ONCE": "1"})
        self.assertEqual(ea["STRATA_PF_GDN_GRAM_ONCE"], "0")

    def test_r17_gdn_receipts_require_exact_coverage_and_isolated_flags(self):
        schedule = "strata prefill: KV comparison chunks=4096,4095\n"
        def trace(kind, mode):
            return [f"strata prefill: gfx1101 GDN {kind} once mode={mode} layer={layer} pos={pos} "
                    f"rows={rows} HK=16 HV=32 H16=1 BF16=0"
                    for pos, rows in ((0, 4096), (4096, 4095))
                    for layer in range(40) if layer % 4 != 3]
        for arm, flag, kind, decay in (
                ("gdn-rms-share", "RMS_SHARE", "RMS", "1"),
                ("gdn-conv-norm-once", "CONV_NORM_ONCE", "conv norm", "0"),
                ("gdn-v-half", "V_HALF", "V half", "0"),
                ("gdn-direct-out", "DIRECT_OUT", "direct out", "0")):
            a, b = bench.arm_env(arm)
            self.assertEqual(b, a | {"STRATA_PF_GDN_" + flag: "1"})
            self.assertEqual(a["STRATA_PF_GDN_DECAY_ONCE"], decay)
            self.assertEqual(a["STRATA_PF_GDN_GRAM_ONCE"], "0")
            alternate = "CONV_NORM_ONCE" if flag == "RMS_SHARE" else "RMS_SHARE"
            self.assertEqual(a["STRATA_PF_GDN_" + alternate], "0")
            prerequisite = trace("decay", 1) if decay == "1" else []
            read = lambda side, lines: bench.gdn_r17_once_evidence(
                schedule + "\n".join(lines), arm, side, 8192)
            self.assertEqual(read("A", prerequisite + trace(kind, 0)),
                             read("B", prerequisite + trace(kind, 1)))
            all_good = trace(kind, 1)
            for bad in (all_good[:-1], all_good + all_good[0:1], trace(kind, 0),
                        [all_good[0].replace("H16=1", "H16=0"), *all_good[1:]],
                        [all_good[0].replace("pos=0", "pos=4096"), *all_good[1:]]):
                with self.assertRaises(ValueError):
                    read("B", prerequisite + bad)
            if prerequisite:
                with self.assertRaises(ValueError):
                    read("B", prerequisite[:-1] + all_good)

    def test_gdn_factors_needs_both_gram_and_decay_evidence(self):
        prefix = "strata prefill: KV comparison chunks=8191\n"
        def marker(kind, mode):
            return [f"strata prefill: gfx1101 GDN {kind} once mode={mode} layer={l} pos=0 "
                    "rows=8191 HK=16 HV=32 H16=1 BF16=0" for l in range(40) if l % 4 != 3]
        gram, decay, factors = marker("Gram", 1), marker("decay", 1), marker("factors", 1)
        read = lambda lines: bench.gdn_r17_once_evidence(prefix + "\n".join(lines), "gdn-factors-once", "B", 8192)
        self.assertEqual(read(gram + decay + factors)["layers"], 30)
        for lines in (gram + factors, decay + factors, gram + decay[:-1] + factors, gram + decay + factors[:-1]):
            with self.assertRaises(ValueError):
                read(lines)

    def test_gdn_causal_p_requires_completed_gram_prerequisite(self):
        diag = "strata prefill: KV comparison chunks=8191\n"
        def trace(kind, mode):
            return [f"strata prefill: gfx1101 GDN {kind} once mode={mode} layer={l} pos=0 "
                    "rows=8191 HK=16 HV=32 H16=1 BF16=0" for l in range(40) if l % 4 != 3]
        def read(side, lines):
            return bench.gdn_r17_once_evidence(diag + "\n".join(lines), "gdn-causal-p", side, 8192)
        gram, a, b = trace("Gram", 1), trace("causal P", 0), trace("causal P", 1)
        self.assertEqual(read("A", gram + a), read("B", gram + b))
        for invalid in (b, gram[:-1] + b, trace("Gram", 0) + b, gram + b[:-1], gram + a):
            with self.assertRaises(ValueError):
                read("B", invalid)
        ea, eb = bench.arm_env("gdn-causal-p")
        self.assertEqual(eb, ea | {"STRATA_PF_GDN_CAUSAL_P": "1"})
        self.assertEqual(ea["STRATA_PF_GDN_GRAM_ONCE"], "1")
        self.assertEqual(ea["STRATA_PF_GDN_DIRECT_OUT"], "0")

    def test_moe_receipts_cover_all_prefill_chunks_and_layers(self):
        chunks = "strata prefill: KV comparison chunks=8190,1\n"
        for arm, label, extra, flag in (
                ("moe-combine-reuse", "combine reuse", " dm16=0", "COMBINE_REUSE"),
                ("moe-direct-ids", "direct IDs", "", "DIRECT_IDS"),
                ("moe-group-copy-pair", "group copy pair", "", "GROUP_COPY_PAIR")):
            def receipts(mode):
                return [f"strata prefill: MoE {label} mode={mode} layer={layer} pos={pos} rows={rows}{extra}"
                        for pos, rows in ((0, 8190), (8190, 1)) for layer in range(40)]
            read = lambda side, log: bench.moe_r17_evidence(chunks + "\n".join(log), arm, side, 8192)
            self.assertEqual(read("A", receipts(0)), read("B", receipts(1)))
            b = receipts(1)
            for invalid in (b[:-1], b + b[-1:], [b[0].replace("pos=0", "pos=90"), *b[1:]],
                            [x.replace(label, "other") for x in b], receipts(0)):
                with self.assertRaises(ValueError):
                    read("B", invalid)
            a, b = bench.arm_env(arm)
            self.assertEqual(b, a | {"STRATA_PF_MOE_" + flag: "1"})
            self.assertEqual(a["STRATA_PF_DM16"], "0")

    def test_hc_r17_receipt_requires_full_r16_stage_and_matched_widths(self):
        for arm, widths, stage, flag in (
                ("hc-input-down-pair", (1,), "down pair", "DOWN_PAIR"),
                ("hc-input-local-q8", (1,), "local Q8", "UP_Q8"),
                ("hc-input-local-q8-multi", (2, 3), "local Q8", "UP_Q8")):
            fold = "once" if widths == (1,) else "multi"
            folded = [f"strata HC fold {fold}: gfx1101 2048x256 T={t} layers=40 halves=80" for t in widths]
            r16 = [f"strata HC input once: gfx1101 2048x256 T={t} layers=40 halves=80" for t in widths]
            r17 = [f"strata HC input {stage}: gfx1101 2048x256 T={t} layers=40 halves=80" for t in widths]
            read = lambda side, log: bench.measured_candidate_dispatch(arm, side, "\n".join(log), 95324)
            self.assertEqual(read("A", folded + r16), list(widths))
            self.assertEqual(read("B", folded + r16 + r17), list(widths))
            for side, invalid in (("A", folded + r16 + r17), ("B", folded + r16),
                                  ("B", folded + r17), ("B", folded + r16 + r17[1:]),
                                  ("B", folded + r16 + r17 + r17)):
                with self.assertRaises(ValueError):
                    read(side, invalid)
            a, b = bench.arm_env(arm)
            self.assertEqual(b, a | {"STRATA_RDNA_GR_INPUT_" + flag: "1"})
            self.assertEqual(a["STRATA_RDNA_GR_INPUT_ONCE"], "1")
            self.assertEqual(a["STRATA_QFUSE_HC"], "0" if flag == "DOWN_PAIR" else "1")

    def test_qsa_rope_coverage_and_index_tail_partial_chunks(self):
        text = "strata prefill: KV comparison chunks=8191,2,1\n"
        a = ["strata prefill: QSA RoPE share mode=0 pos=0 rows=8191 heads=1802020 reused=0 pairs=0"]
        b = ["strata prefill: QSA RoPE share mode=1 pos=0 rows=8191 heads=1802020 reused=1802020 pairs=262112"]
        read = lambda side, log: bench.qsa_r17_rope_evidence(text + "\n".join(log), side, 8195)
        self.assertEqual(read("A", a), read("B", b))
        for invalid in ([], b + b, [b[0].replace("pairs=262112", "pairs=262113")],
                        [b[0].replace("heads=1802020", "heads=1802019")],
                        [b[0].replace("pos=0", "pos=8")], a):
            with self.assertRaises(ValueError):
                read("B", invalid)
        def tail(mode):
            return [f"strata prefill: QSA indexer tail mode={mode} layer={layer} pos={pos} rows={rows} reuse=0"
                    for pos, rows in ((0, 8191), (8191, 2)) for layer in range(3, 40, 4)]
        read = lambda side, log: bench.qsa_r17_tail_evidence(text + "\n".join(log), side, 8195)
        a, b = tail(0), tail(1)
        self.assertEqual(read("A", a), read("B", b))
        for invalid in (b[:-1], b + b[:1], [b[0].replace("reuse=0", "reuse=4"), *b[1:]],
                        [b[0].replace("layer=3", "layer=2"), *b[1:]], a):
            with self.assertRaises(ValueError):
                read("B", invalid)
        with self.assertRaises(ValueError):
            read("A", [a[0].replace("reuse=0", "reuse=1"), *a[1:]])
        aligned = text.replace("8191,2,1", "8192")
        full = [f"strata prefill: QSA indexer tail mode=1 layer={layer} pos=0 rows=8192 reuse=3"
                for layer in range(3, 40, 4)]
        bench.qsa_r17_tail_evidence(aligned + "\n".join(full), "B", 8193)
        with self.assertRaises(ValueError):
            bench.qsa_r17_tail_evidence(aligned + "\n".join(full).replace("reuse=3", "reuse=0"), "B", 8193)
        for arm, variable in (("qsa-rope-share", "PF_QSA_ROPE_SHARE"), ("qsa-index-tail", "PF_QSA_INDEX_TAIL")):
            a, b = bench.arm_env(arm)
            self.assertEqual(b, a | {"STRATA_" + variable: "1"})

    def test_swift_index_wave_requires_complete_and_exclusive_dispatch(self):
        prefix = "strata prefill: KV comparison chunks=8191,2,1\n"
        def marker(mode):
            return [f"strata prefill: Swift QSA index wave mode={mode} layer={layer} pos={pos} rows={rows} blocks={count}"
                    for pos, rows, count in ((0, 8191, 2047), (8191, 2, 1)) for layer in range(3, 40, 4)]
        read = lambda side, log: bench.swift_index_wave_evidence(prefix + "\n".join(log), side, 8195)
        a, b = marker(0), marker(1)
        self.assertEqual(read("A", a), read("B", b))
        for bad in ([], a, b[:-1], b + b[:1], [b[0].replace("2047", "2048"), *b[1:]],
                    [b[0].replace("layer=3", "layer=4"), *b[1:]], [*b, "strata prefill: QSA indexer tail mode=1"],
                    [*b, b[0] + " extra"]):
            with self.assertRaises(ValueError):
                read("B", bad)
        a_env, b_env = bench.arm_env("qsa-index-wave")
        self.assertEqual(b_env, a_env | {"STRATA_SWIFT_QSA_INDEX_WAVE": "1"})
        self.assertEqual(a_env["STRATA_SWIFT_QSA_INDEX_WAVE"], "0")
        self.assertEqual(a_env["STRATA_INDEXER_PER_TOKEN"], "0")
        self.assertNotIn("STRATA_PF_QSA_INDEX_TAIL", a_env)
        with self.assertRaisesRegex(ValueError, "clean timing"):
            bench.validate(SimpleNamespace(arm="qsa-index-wave", expert_cache_slots=40, decode_bin_tokens=1))

    def test_hc_down_q8_requires_mirror_on_both_sides_and_completion_on_b_only(self):
        arm = "hc-input-down-q8"
        common = ["strata HC fold once: gfx1101 2048x256 T=1 layers=40 halves=80",
                  "strata HC input once: gfx1101 2048x256 T=1 layers=40 halves=80",
                  "strata HC Down exact Q8: prepared 80 matrices, +178257920 bytes residency"]
        b = ["strata HC input Down Q8: gfx1101 2048x256 T=1 layers=40 halves=80"]
        read = lambda side, lines: bench.measured_candidate_dispatch(arm, side, "\n".join(lines), 95324)
        self.assertEqual(read("A", common), read("B", common + b))
        for side, log in (("A", common[:-1]), ("A", common + b), ("B", common),
                          ("B", common[:-1] + b), ("B", common + b + b)):
            with self.assertRaises(ValueError):
                read(side, log)
        a, b = bench.arm_env(arm)
        self.assertEqual(b, a | {"STRATA_RDNA_GR_INPUT_DOWN_Q8": "1"})
        self.assertEqual(a["STRATA_HC_DOWN_EXACT_LOAD"], "1")
        self.assertEqual(a["STRATA_RDNA_GR_INPUT_DOWN_PAIR"], "0")

    def test_r18_mtp_receipts_validate_real_draft_or_complete_prefill(self):
        prefix = "strata mtp: K/V-only injection "
        def evidence(mode):
            return f"{prefix}mode={mode} pos=0 rows=4096\n{prefix}mode={mode} pos=4096 rows=4095"
        a, b = evidence(0), evidence(1)
        read = lambda side, text: bench.mtp_kv_injection_evidence(text, side, 8192)
        self.assertEqual(read("A", a), read("B", b))
        for invalid in (b.splitlines()[0], b.replace("pos=4096", "pos=4095"),
                        b.replace("rows=4095", "rows=4096"), a):
            with self.assertRaises(ValueError):
                read("B", invalid)
        arm = "mtp-fuse-qkv"
        marker = "strata mtp: single-row QKV mode=1 K=512 V=512 Q=8192"
        self.assertTrue(bench.measured_candidate_dispatch(arm, "B", marker, 95324))
        self.assertTrue(bench.measured_candidate_dispatch(arm, "A", marker.replace("mode=1", "mode=0"), 95324))
        for invalid in ("", marker + "\n" + marker, marker.replace("Q=8192", "Q=4096")):
            with self.assertRaises(ValueError):
                bench.measured_candidate_dispatch(arm, "B", invalid, 95324)

    def test_h11p_pair_prefix_audits_native_batch_multiset(self):
        clue = "strata prefill: KV comparison chunks=8191\n"
        start = "strata prefill: h11p pair prefix "
        a = [start + "mode=0 rows=12345 begin=0 end=32 gu=18 down=18",
             start + "mode=0 rows=5431 begin=32 end=80 gu=18 down=21"]
        b = [line.replace("mode=0", "mode=1") for line in reversed(a)]
        read = lambda side, log: bench.h11p_pair_prefix_evidence(clue + "\n".join(log), side, 8192)
        self.assertEqual(read("A", a), read("B", b))
        for invalid in ([], [b[0].replace("end=80", "end=32"), *b[1:]],
                        [b[0].replace("end=80", "end=161"), *b[1:]],
                        [b[0].replace("gu=18", "gu=255"), *b[1:]],
                        [b[0].replace("down=21", "down=255"), *b[1:]], a):
            with self.assertRaises(ValueError):
                read("B", invalid)
        self.assertNotEqual(read("A", a), read("B", b[:1]))
        arm = "h11p-pair-prefix"
        ea, eb = bench.arm_env(arm)
        self.assertEqual(eb, ea | {"STRATA_PF_H11P_PAIR_PREFIX": "1"})
        self.assertEqual(ea["STRATA_PF_F16"], "2")

    def test_h11p_short_prefix_routes_require_matching_consumers(self):
        clue = "strata prefill: KV comparison chunks=8191\n"
        for arm, variant, wide, reuse in (
            ("h11p-short-prefix", "narrow", "0", "0"),
            ("h11p-wide-prefix", "wide", "1", "0"),
            ("h11p-scale-prefix", "scale", "1", "1"),
        ):
            a, b = bench.arm_env(arm)
            self.assertEqual(b, a | {"STRATA_PF_H11P_PAIR_PREFIX": "1"})
            self.assertEqual(a["STRATA_PF_H11P_PAIR_PREFIX"], "0")
            self.assertEqual(a["STRATA_PF_H11P_B_SHORT"], "1")
            self.assertEqual(a["STRATA_PF_ROUTE_LOCAL"], "1")
            self.assertEqual(a["STRATA_PF_H11P_IQ3_WIDE"], wide)
            self.assertEqual(a["STRATA_PF_H11P_IQ3_SCALE_REUSE"], reuse)
            self.assertEqual(a["STRATA_PF_H11P_FOLD"], "0")
            self.assertEqual(a["STRATA_PF_H11P_B_TAIL_ZERO"], "0")
            self.assertIn(arm, bench.STRUCTURAL_PREFILL_ARMS)
            self.assertIn(arm, bench.PLAIN_ONLY_ARMS)
            line = f"strata prefill: h11p short prefix {variant} mode=1 rows=65528 begin=0 end=128 gu=18 down=21"
            other = line.replace("begin=0 end=128", "begin=128 end=256")
            cta = "strata prefill: CTA-local fused MoE routing (65528 entries, 256 experts, 64 tiles)"
            logs = "\n".join((cta, line, other))
            read = lambda side, log: bench.h11p_short_prefix_evidence(clue + log, arm, side, 8192, [(18, 21)])
            good = read("B", logs)
            self.assertEqual(good, read("A", logs.replace("mode=1", "mode=0")))
            for bad in ("", line, logs + "\n" + line, logs.replace(cta,""), logs.replace("64 tiles", "63 tiles"),
                        logs.replace("mode=1", "mode=0"), logs.replace("65528", "32767"),
                        logs.replace("65528", "65529"), logs.replace("gu=18", "gu=12"),
                        logs.replace("down=21", "down=18"), logs.replace("end=128", "end=129"),
                        logs.replace("end=128", "end=127"), logs.replace(other, line),
                        logs.replace("short prefix " + variant, "pair prefix"),
                        logs + "\n" + line.replace(variant, "partial")):
                with self.assertRaises(ValueError):
                    read("B", bad)

    def test_h11p_fold_modes_check_exact_iq3_shapes(self):
        prefix = "strata prefill: KV comparison chunks=8191\nstrata prefill: h11p fold "
        row = "mode=0 rows=32768 begin=0 end=64 gu=18 down=21"
        for arm, mode in (("h11p-fold-gu", 2), ("h11p-fold-down", 3)):
            a, b = bench.arm_env(arm)
            self.assertEqual(b, a | {"STRATA_PF_H11P_FOLD": str(mode)})
            good = prefix + row.replace("mode=0", f"mode={mode}")
            self.assertEqual(bench.h11p_fold_evidence(prefix + row, "A", 8192, mode),
                             bench.h11p_fold_evidence(good, "B", 8192, mode))
            for invalid in (good.replace("end=64", "end=129"), good.replace("down=21", "down=20"),
                            good.replace("32768", "32767"), prefix + row):
                with self.assertRaises(ValueError):
                    bench.h11p_fold_evidence(invalid, "B", 8192, mode)

    def test_qsa_prefill_page_wave_proves_dense_omission_and_sparse_dispatch(self):
        a, b = bench.arm_env("pf-qsa-page-wave")
        self.assertEqual(a | {"STRATA_PF_QSA_PAGE_WAVE": "1"}, b)
        self.assertEqual(a["STRATA_SHELF_QSA_DENSE"], "1")
        def log(mode):
            return [f"strata prefill: QSA page wave mode={mode} layer={layer} pos={pos} rows=8192 "
                    f"dense={dense} omitted={mode*dense} gated=1"
                    for pos, dense in ((0, 2048), (8192, 0)) for layer in range(3, 40, 4)]
        def read(side, lines):
            return bench.qsa_prefill_page_wave_evidence(
                "strata prefill: KV comparison chunks=8192,8192,1\n" + "\n".join(lines), side, 16386)
        trial = log(1)
        self.assertEqual(read("A", log(0)), read("B", trial))
        for bad in [log(0), trial[:-1], trial + trial[:1],
                    *([trial[0].replace(old, new), *trial[1:]] for old, new in
                      [("omitted=2048", "omitted=0"), ("gated=1", "gated=0"), ("pos=0", "pos=8192"),
                       ("dense=2048", "dense=2051")])]:
            with self.assertRaises(ValueError):
                read("B", bad)

    def test_df2_port_arms_isolate_the_intended_switch_and_receipt(self):
        for arm, flag in (("df2-mask-reuse", "MASK_REUSE"), ("df2-warm-cap", "WARM_CAP")):
            a, b = bench.arm_env(arm)
            self.assertEqual(a | {f"STRATA_DF2_{flag}": "1"}, b)
            self.assertEqual(a["STRATA_DF2_CAUSAL_PREFIX"], "0")
        mask = bench.df2_port_receipt
        for side, mode in (("A", 0), ("B", 1)):
            row = f"strata dflash2: mask reuse={mode} width=2048 rows={8 if mode == 0 else 2}"
            self.assertTrue(mask("df2-mask-reuse", row, side, 4))
            for bad in (row.replace("2048", "2560"), row.replace(f"reuse={mode}", "reuse=ineligible"), row + "\n" + row):
                with self.assertRaises(ValueError):
                    mask("df2-mask-reuse", bad, side, 4)
            for cap in (4, 6):
                expected = cap if mode == 1 else 8
                line = f"strata dflash2: warm cap={mode} prepared={expected} drafts={cap-1}"
                self.assertTrue(mask("df2-warm-cap", line, side, cap))
                with self.assertRaises(ValueError):
                    mask("df2-warm-cap", line.replace(f"prepared={expected}", "prepared=3"), side, cap)

    def test_staged_qsa_arms_require_executed_mode_on_each_eligible_layer(self):
        for name, mode in (("pf-qsa-stage-rows", 1), ("pf-qsa-stage-q", 2)):
            a, b = bench.arm_env(name)
            self.assertEqual(a["STRATA_PA_STAGE_ROWS"], str(mode - 1))
            self.assertEqual(a | {"STRATA_PA_STAGE_ROWS": str(mode)}, b)
            self.assertEqual(a["STRATA_PF_KV_PAGED"], "0")
            for unset in ("STRATA_PF_QSA_PAGE_WAVE", "STRATA_PF_QSA_IDENTITY_ROWS"):
                self.assertNotIn(unset, a)
                self.assertNotIn(unset, b)
            def log(m):
                return [f"strata prefill: QSA staged rows mode={m} layer={layer} pos={pos} rows=8192 gated=1 fast=0"
                        for pos in (0, 8192) for layer in range(3, 40, 4)]
            def read(m, lines):
                return bench.qsa_prefill_stage_rows_evidence(
                    "strata prefill: KV comparison chunks=8192,8192,55\n" + "\n".join(lines), 16440, m)
            trial = log(mode)
            self.assertEqual(read(mode - 1, log(mode - 1)), read(mode, trial))
            for bad in (log(mode - 1), trial[:-1], trial[:-1] + trial[:1],
                        *([trial[0].replace(old, new), *trial[1:]] for old, new in
                          (("gated=1", "gated=0"), ("pos=0", "pos=8192"),
                           ("rows=8192", "rows=8191"), ("fast=0", "fast=1")))):
                with self.assertRaises(ValueError):
                    read(mode, bad)

    def test_qsa_paged_wave_controls_and_complete_group_coverage(self):
        a, b = bench.arm_env("pf-qsa-paged-wave")
        self.assertEqual(a | {"STRATA_PF_QSA_PAGE_WAVE": "1"}, b)
        self.assertEqual(a["STRATA_PF_KV_PAGED"], "1")
        self.assertEqual(a["STRATA_PF_KV_PAGE_CANDIDATES"], "1")
        header = ("strata prefill: KV comparison chunks=8192,8192,1\n"
                  "strata prefill: exact QSA page candidates (paged resolve)\n")
        def rows(mode):
            return [f"strata prefill: QSA paged wave mode={mode} layer={layer} pos={pos} rows=8192 "
                    f"dense={dense} omitted={mode*dense} groups={groups} ran={groups} covered=8192 gated=1"
                    for pos, dense, groups in ((0, 2048, 193), (8192, 0, 2731)) for layer in range(3, 40, 4)]
        def read(side, lines):
            return bench.qsa_prefill_paged_wave_evidence(header + "\n".join(lines), side, 16386, 8192)
        self.assertEqual(read("A", rows(0)), read("B", rows(1)))
        trial = rows(1)
        for bad in (trial[1:], trial + trial[:1], rows(0),
                    *([trial[0].replace(old, new), *trial[1:]] for old, new in
                      [("groups=193", "groups=1"), ("ran=193", "ran=192"), ("gated=1", "gated=0"),
                       ("omitted=2048", "omitted=0"), ("covered=8192", "covered=8191")])):
            with self.assertRaises(ValueError):
                read("B", bad)

    def test_df2_prefix_requires_completed_exact_solo_gfx1101_per_cap(self):
        arm = "df2-causal-prefix"
        a, b = bench.arm_env(arm)
        self.assertEqual(b, a | {"STRATA_DF2_CAUSAL_PREFIX": "1"})
        startup = ("strata generate: GPU 0: AMD Radeon RX 7800 XT (gfx1101)\n"
                   "strata generate: DFlash2 drafter on (draft.df2p, graphs captured in 191 ms), "
                   "no MTP layer is loaded (--draft-fallback none)\n"
                   "strata dflash2: 4-token draft head (0.0 MiB), drafter 392 MiB of VRAM (Q4_0 weights)\n"
                   "strata dflash2: selector codebooks: Q4_0 rows (about 174 MiB less than bf16)\n")
        for cap in (4, 6):
            offers = 5 * (cap-1)
            output = (f"speculation 6 rounds of {cap}, drafts accepted 2 of {offers} ({2/offers:.3f}), 1.33 tokens per round\n"
                      + "accepted per round 0:4 1:2 " + " ".join(f"{i}:0" for i in range(2,cap)) + "\n")
            def row(mode, completed=5, omitted=0, digest="f01cba9812345678"):
                return (f"strata dflash2: causal prefix mode={mode} physical=8 active={cap} drafts={cap-1} "
                        f"layers=1 completed={completed} ineligible={omitted} digest={digest}\n")
            def read(side, text, out=output):
                return bench.df2_prefix_evidence(out, text, side, cap, 4, 8)
            baseline, candidate = read("A", startup + row(0)), read("B", startup + row(1))
            self.assertEqual(baseline["df2_capture_ms"], 191)
            self.assertEqual(candidate["df2_capture_ms"], 191)
            bench.candidate_pair(arm, baseline, candidate | {"df2_capture_ms": 97})
            for bad in (startup, startup + row(0), startup + row(1, completed=4),
                        startup + row(1, omitted=1), startup + row(1) + row(1),
                        startup.replace("gfx1101", "gfx1201") + row(1),
                        startup.replace("4-token", "9-token") + row(1),
                        startup.replace("no MTP layer is loaded", "the MTP layer stays") + row(1),
                        startup + row(1).replace("physical=8", "physical=16"),
                        startup + row(1).replace(f"active={cap}", "active=8")):
                with self.assertRaises(ValueError):
                    read("B", bad)
            with self.assertRaises(ValueError):
                read("B", startup + row(1), output + "lookup chain 1 windows, chained drafts accepted 0 of 1\n")
            with self.assertRaises(ValueError):
                bench.candidate_pair(arm, baseline, read("B", startup + row(1, digest="f01cba9812345679")))

    @staticmethod
    def df2_prefix_pack(*, wrong=None, layers=1):
        mats = ["fc.weight", "candidate_selector.hidden_projection.weight",
                "candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook",
                *(f"layers.{layer}." + name + ".weight" for layer in range(layers) for name in (
                    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
                    "attention_conv.kernel_projection", "mlp_conv.kernel_projection"))]
        lines = ["cfg hidden 2048", f"cfg layers {layers}", "cfg heads 16", "cfg kv_heads 2",
                 "cfg head_dim 128", "cfg rank 256", "cfg inter 6144", "cfg vocab 248320",
                 "cfg taps 4,12,20,28,36"]
        for i, name in enumerate(mats):
            dtype = ("bf16" if "codebook" in name else "q8_0") if name == wrong else "q4_0"
            cols = 256 if "codebook" in name else 32
            size = cols * 2 if dtype == "bf16" else cols // 32 * (34 if dtype == "q8_0" else 18)
            lines.append(f"t {name} {dtype} 1 {cols} {i * 512} {size}")
        lines.append("end")
        index = ("\n".join(lines) + "\n").encode()
        index += b" " * (-(len(index) + 12) % 4096)
        return b"DF2P" + struct.pack("<II", 1, len(index)) + index + bytes(len(mats) * 512)

    def test_df2_prefix_rejects_pinned_non_q4_members_even_if_runtime_branding_says_q4(self):
        argv, df2 = self.df2_prefix_args()
        args = bench.parse_args(argv + ["--df2-cap", "4", "--dry-run"])
        for name in ("layers.0.self_attn.v_proj.weight", "candidate_selector.successor_codebook"):
            with self.subTest(name=name):
                df2.write_bytes(self.df2_prefix_pack(wrong=name))
                receipt = args.inplace_receipt
                manifest = json.loads(receipt.read_text())
                manifest["inputs_sha256"][df2.name] = hashlib.sha256(df2.read_bytes()).hexdigest()
                receipt.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "DF2P Q4_0 layout"):
                    bench.run(args)

    def df2_prefix_args(self):
        opts, _ = self.setup_inplace()
        paths = self.paths
        df2 = paths["vocab"].parent / "dflash2-q4.df2p"
        df2.write_bytes(self.df2_prefix_pack())
        receipt = df2.parent / "actual-assets.json"
        manifest = json.loads(receipt.read_text())
        files = manifest["inputs_sha256"]
        files[df2.name] = hashlib.sha256(df2.read_bytes()).hexdigest()
        receipt.write_text(json.dumps(manifest))
        argv = [arg for i, arg in enumerate(self.args) if arg != "--mtp" and (i == 0 or self.args[i-1] != "--mtp")]
        argv += list(opts) + ["--arm", "df2-causal-prefix", "--df2-pack", str(df2),
                              "--decode-wall-receipt", "--expert-cache-slots", "40", "--max-new", "8"]
        return argv, df2

    def test_full_expert_placement_can_have_a_proven_zero_ram_complement(self):
        def placement(slots, ram="0.00", lock="pageable"):
            return (f"strata generate: expert cache {slots} slots, 9.00 GiB of VRAM; policy is\n"
                    f"strata generate: pre-filled {slots} of {slots} slots from the profile in 0.1 s (4000 MB/s); slot 0 verified\n"
                    f"strata generate: resident RAM mode: {ram} GiB of experts in RAM ({lock}), "
                    f"{slots} in the GPU cache; adaptive swaps off")
        self.assertEqual(bench.expert_placement(placement(10240), 10240)["ram_gib"], 0.0)
        self.assertEqual(bench.expert_placement(placement(10200, "0.02"), 10200)["ram_gib"], 0.02)
        for note, slots in ((placement(10200), 10200), (placement(10240, lock="locked"), 10240)):
            with self.assertRaisesRegex(ValueError, "resident expert complement changed"):
                bench.expert_placement(note, slots)

    def test_df2_prefix_dry_run_pins_only_actual_assets_and_cap(self):
        argv, df2 = self.df2_prefix_args()
        for cap in (4, 6):
            args = bench.parse_args(argv + ["--df2-cap", str(cap), "--dry-run"])
            plan, _ = bench.run(args)
            self.assertIn(str(df2), plan["inputs"])
            self.assertFalse(any(str(self.paths["mtp"]) in name for name in plan["inputs"]))
            self.assertEqual(plan["commands"]["A"], plan["commands"]["B"])
            cmd = plan["commands"]["A"]
            self.assertNotIn("--mtp", cmd)
            self.assertIn("--greedy", cmd)
            for flag, value in (("--draft","dflash2"),("--draft-fallback","none"),("--draft-model",str(df2)),
                                ("--spec",str(cap)),("--draft-cap",str(cap)),("--mtp-max-t",str(cap)),
                                ("--suffix-draft","0"),("--lookup-chain","0"),("--pipeline-windows","0")):
                self.assertEqual(cmd[cmd.index(flag)+1], value)
            self.assertEqual(plan["env"]["A"]["STRATA_HIP_GRAPH"], "1")
            self.assertEqual(plan["env"]["A"]["STRATA_DF2_ATTN_MODE"], "causal")
            self.assertEqual(plan["env"]["A"] | {"STRATA_DF2_CAUSAL_PREFIX": "1"}, plan["env"]["B"])
        df2.write_bytes(b"wrong draft pack bytes")
        with self.assertRaisesRegex(ValueError, "receipt digest mismatch"):
            bench.run(args)

    def test_ple_q8_verifier_dry_run_uses_plain_t1_and_fixed_placement(self):
        opts, _ = self.setup_inplace()
        argv = self.args + list(opts) + ["--arm", "swift-verify-ple-q8", "--dry-run",
                                         "--expert-cache-slots", "40", "--decode-wall-receipt"]
        args = bench.parse_args(argv)
        report, _ = bench.run(args)
        self.assertTrue(report["status"] == "dry-run")
        self.assertEqual(report["commands"]["A"], report["commands"]["B"])
        self.assertNotIn("--mtp", report["commands"]["A"])
        args.expert_cache_slots = None
        with self.assertRaisesRegex(ValueError, "pinned decode contrasts"):
            bench.run(args)

    def test_df2_prefix_two_caps_complete_quality_and_timed_runs(self):
        argv, df2 = self.df2_prefix_args()
        self.paths["mtp"].rename(self.paths["mtp"].with_name("unavailable-mtp"))
        self.paths["binary"].write_text("""#!/usr/bin/env python3
import os, struct, sys
def flag(name):
    return sys.argv[sys.argv.index(name)+1]
assert "--mtp" not in sys.argv and "--greedy" in sys.argv
assert flag("--draft-fallback") == "none"
cap = int(flag("--draft-cap"))
assert int(flag("--mtp-max-t")) == int(flag("--spec")) == cap
count = int(flag("--max-new"))
rounds = count-2
offered = (rounds-1)*(cap-1)
mode = int(os.environ["STRATA_DF2_CAUSAL_PREFIX"])
def log(text):
    print(text, file=sys.stderr)
log("strata generate: GPU 0: AMD Radeon RX 7800 XT (gfx1101)")
log(f"strata generate: DFlash2 drafter on ({flag('--draft-model')}, graphs captured in 191 ms), no MTP layer is loaded (--draft-fallback none)")
log("strata dflash2: 4-token draft head (0.0 MiB), drafter 392 MiB of VRAM (Q4_0 weights)")
log("strata dflash2: selector codebooks: Q4_0 rows (about 174 MiB less than bf16)")
log("strata generate: expert cache 40 slots, 0.4 GiB of VRAM; policy is")
log("strata generate: pre-filled 40 of 40 slots from the profile in 0.1 s (1 MB/s); slot 0 verified")
log("strata generate: resident RAM mode: 7.0 GiB of experts in RAM (page-locked), 40 in the GPU cache; adaptive swaps off")
log("the GGUF shards in place, no experts.bin")
if "STRATA_LOGITS_DUMP" in os.environ:
    with open(os.environ["STRATA_LOGITS_DUMP"], "wb") as dump:
        where = 2
        for i in range(rounds):
            t = cap if i else 1
            dump.write(struct.pack("<4iq", 0x53474F4C, t, 4, i, where))
            dump.write(struct.pack("<4f", 2, 0, 1, 0)*t)
            where += 2 if i in (1,2) else 1
print("prompt : 1 2 3")
print("output :", "1 "*count)
print("resident RAM 1.00 GiB of experts in RAM, 0 exchanged with the VRAM tier, 0 blob reads from the file")
print("expert tiers decode: RAM 2 blobs, files 0 blobs, 0.0 MB read from the files")
print("prefill expert file bytes: 0")
print(f"decode {count} tokens in 1.0 ms -> {count * 1000:.2f} tok/s")
print("prefill 2 tokens in 1.0 ms -> 2000.00 tok/s (time to first token 1.1 ms)")
print(f"speculation {rounds} rounds of {cap}, drafts accepted 2 of {offered} ({2/offered:.3f}), {1+2/rounds:.2f} tokens per round")
print(f"accepted per round 0:{rounds-2} 1:2", " ".join(f"{i}:0" for i in range(2,cap)))
print(f"native decode wall: committed={count} rounds={rounds} wall_us=2000 final_drain_us=4")
log(f"strata dflash2: causal prefix mode={mode} physical=8 active={cap} drafts={cap-1} layers=1 completed={rounds-1} ineligible=0 digest={cap:016x}")
if "STRATA_DF2_FINAL_WRITES" in os.environ:
    final = int(os.environ["STRATA_DF2_FINAL_WRITES"])
    assert os.environ["STRATA_DF2_SELECTOR_REUSE"] == "0"
    log(f"strata dflash2: final writes mode={final} residual={1-final} planar={1-final}")
""")
        for cap in (4, 6):
            out = df2.parent / f"cap{cap}-out"
            args = bench.parse_args(argv + ["--df2-cap", str(cap), "--out", str(out)])
            with patch.object(bench, "swap", return_value=(0, 0, 0)), patch.object(bench, "swap_used_kib", return_value=0):
                report, ids = bench.run(args)
            self.assertEqual(report["status"], "measured; not a promotion gate")
            self.assertEqual(ids, [1]*8)
            self.assertTrue(report["gates"]["zero_ssd"]["pass"])
            self.assertIn("quality_all_windows_sha256", report)
            self.assertEqual([r["side"] for r in report["runs"]], list("ABBAAB"))
            self.assertTrue(all(r["df2_prefix_route"]["active_rows"] == cap for r in report["runs"]))
            self.assertEqual(report["summary"]["B"]["committed_per_wall_second"]["median"], 4000)

        # The new final-writes contrast requires the five actual Swift layers.
        args = bench.parse_args(argv + ["--arm", "df2-final-writes", "--df2-cap", "4",
                                       "--out", str(df2.parent / "final-writes")])
        with self.assertRaisesRegex(ValueError, "5-layer Swift"):
            bench.run(args)
        df2.write_bytes(self.df2_prefix_pack(layers=5))
        manifest = json.loads(args.inplace_receipt.read_text())
        manifest["inputs_sha256"][df2.name] = hashlib.sha256(df2.read_bytes()).hexdigest()
        args.inplace_receipt.write_text(json.dumps(manifest))
        with patch.object(bench, "swap", return_value=(0, 0, 0)), patch.object(bench, "swap_used_kib", return_value=0):
            report, ids = bench.run(args)
        self.assertEqual(ids, [1] * 8)
        self.assertEqual(report["quality_kl"], [0.0] * 8)
        self.assertTrue(all(r["df2_port_route"]["planar"] == int(r["side"] == "A") for r in report["runs"]))

    def test_qsa_identity_rows_rejects_remapped_or_incomplete_staged_geometry(self):
        text = "strata prefill: KV comparison chunks=8191,1\n"
        def log(mode):
            return [f"strata prefill: QSA identity rows mode={mode} layer={layer} pos=0 rows=8191 pages=8192 gated=1"
                    for layer in range(3, 40, 4)]
        read = lambda side, lines: bench.qsa_identity_rows_evidence(text + "\n".join(lines), side, 8193)
        b = log(1)
        self.assertEqual(read("A", log(0)), read("B", b))
        for bad in (b[:-1], b + b[:1], [b[0].replace("gated=1", "gated=0"), *b[1:]],
                    [b[0].replace("pages=8192", "pages=2000"), *b[1:]], log(0)):
            with self.assertRaises(ValueError):
                read("B", bad)

    def test_qsa_merge_owner_requires_matching_completed_dispatch_mode(self):
        marker = "strata qsa decode: merge owner mode=1 rows=1 heads=16 cap_chunks=33 min_live_chunks=32"
        read = lambda side, text: bench.measured_candidate_dispatch("qsa-merge-owner", side, text, 95324)
        self.assertTrue(read("B", marker))
        self.assertTrue(read("A", marker.replace("mode=1", "mode=0")))
        for invalid in ("", marker + "\n" + marker, marker.replace("rows=1", "rows=2"),
                        marker.replace("min_live_chunks=32", "min_live_chunks=1")):
            with self.assertRaises(ValueError):
                read("B", invalid)

    def test_hc_input_once_needs_full_fold_and_each_candidate_width(self):
        for arm, widths, fold in (("hc-input-once", (1,), "once"), ("hc-input-multi", (2, 3), "multi")):
            tags = [f"strata HC fold {fold}: gfx1101 2048x256 T={t} layers=40 halves=80" for t in widths]
            inputs = [f"strata HC input once: gfx1101 2048x256 T={t} layers=40 halves=80" for t in widths]
            dispatch = lambda side, log: bench.measured_candidate_dispatch(arm, side, "\n".join(log), 95324)
            self.assertEqual(dispatch("A", tags), list(widths))
            self.assertEqual(dispatch("B", tags + inputs), list(widths))
            for side, bad in (("A", tags + inputs), ("B", tags), ("B", tags + inputs[:-1]),
                              ("B", tags + inputs + inputs), ("B", tags + [i.replace("halves=80", "halves=79") for i in inputs])):
                with self.assertRaises(ValueError):
                    dispatch(side, bad)
            ea, eb = bench.arm_env(arm)
            self.assertEqual(eb, ea | {"STRATA_RDNA_GR_INPUT_ONCE": "1"})
            self.assertEqual(ea["STRATA_RDNA_GR_DOWN_RW"], "2")

    def test_gdn_compositions_require_both_producer_and_consumer(self):
        def receipt(kind, mode):
            return "\n".join(f"strata prefill: gfx1101 GDN {kind} once mode={mode} layer={i} pos=0 rows=8192 HK=16 HV=32 H16=1 BF16=0"
                              for i in range(40) if i % 4 != 3)
        prefix = "strata prefill: KV comparison chunks=8192\n"
        for arm, target, prerequisites in (
            ("gdn-gram-gate", "Gram gate", ("Gram", "decay", "factors")),
            ("gdn-conv-bundle-norm", "conv bundle", ("conv norm",)),
            ("gdn-bundle-inline-gate", "Gram gate", ("Gram", "decay", "factors", "conv bundle", "conv norm")),
            ("gdn-inline-gate-history", "conv bundle", ("Gram", "decay", "factors", "Gram gate", "conv norm")),
        ):
            a, b = bench.arm_env(arm)
            changed = {k for k in b if a.get(k) != b[k]}
            self.assertEqual(changed, {"STRATA_" + bench.ARMS[arm][0]})
            for side in "AB":
                route = receipt(target, int(side == "B"))
                required = [receipt(k, 1) for k in prerequisites]
                good = prefix + "\n".join([route, *required])
                self.assertEqual(bench.gdn_composed_evidence(good, arm, side, 8193), {"chunks": [8192], "layers": 30})
                for dropped in required + [route]:
                    with self.assertRaises(ValueError):
                        bench.gdn_composed_evidence(good.replace(dropped, ""), arm, side, 8193)

    def test_packed_ids_arm_requires_real_paired_t4_on_the_same_head(self):
        args, _ = self.setup_inplace(95324)
        self.assertEqual(self.run_bench(*args, "--arm", "mtp-q4-packed-ids", "--expert-cache-slots", "40",
                                        "--decode-wall-receipt", "--max-new", "8", "--dry-run"), 0)
        plan = json.loads(self.stdout.getvalue())
        a, b = plan["env"]["A"], plan["env"]["B"]
        self.assertEqual(b, a | {"STRATA_MTP_SKIP_UNUSED_PROB": "1"})
        for flag in ("STRATA_MTP_Q4_PACKED_IDS", "STRATA_MTP_Q4_PACKED", "STRATA_MTP_Q4_FUSED_ARGMAX"):
            self.assertEqual(a[flag], "1")
        self.assertEqual(a["STRATA_MTP_Q4_ORDERED"], "0")
        for cmd in plan["commands"].values():
            self.assertEqual(cmd[cmd.index("--mtp-q4") + 1], "head")
            self.assertEqual(cmd[cmd.index("--mtp-max-t") + 1], "4")
        diagnostic = ("strata mtp: unused probability mode=1 rows=95324 neural=6\n"
                      "strata mtp: packed Wave32 IDs mode=1 rows=95324 completed=6")
        totals = dict(rounds=3, width=4, drafts=6)
        self.assertEqual(bench.packed_ids_evidence(diagnostic, "B", totals)["neural"], 6)
        for bad in (diagnostic.splitlines()[0], diagnostic.replace("completed=6", "completed=5"),
                    diagnostic.replace("mode=1", "mode=0"), diagnostic.replace("neural=6", "neural=4")):
            with self.assertRaises(ValueError):
                bench.packed_ids_evidence(bad, "B", totals)

    def test_h11p_scale_uses_same_wide_iq3_schedule(self):
        arm = "h11p-iq3-scale-reuse"
        a, b = bench.arm_env(arm)
        self.assertEqual(b, a | {"STRATA_PF_H11P_IQ3_SCALE_REUSE": "1"})
        self.assertEqual(a["STRATA_PF_H11P_IQ3_WIDE"], "1")
        self.assertEqual(a["STRATA_PF_H11P_FOLD"], "0")
        diagnostic = ("strata prefill: KV comparison chunks=8192\n"
                      "strata prefill: h11p IQ3 scale reuse mode=1 rows=65536 begin=0 end=128 gu=18 down=21")
        self.assertEqual(bench.h11p_scale_evidence(diagnostic, "B", 8193),
                         {"chunks": [8192], "batches": [[65536, 0, 128, 18, 21]]})
        for malformed in ("", diagnostic.replace("gu=18", "gu=12"),
                          diagnostic.replace("65536", "66666"), diagnostic.replace("mode=1", "mode=0")):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                bench.h11p_scale_evidence(malformed, "B", 8193)

    def test_mtp_live_attention_isolates_capped_serial_draft_and_rejects_fallback(self):
        arm = "mtp-attn-live-chunks"
        args, _ = self.setup_inplace(95324)
        opts = (*args, "--arm", arm, "--expert-cache-slots", "40", "--decode-wall-receipt",
                "--max-context", "40962", "--max-new", "8", "--dry-run")
        self.assertEqual(self.run_bench(*opts), 0, self.stderr.getvalue())
        plan = json.loads(self.stdout.getvalue())
        a, b = plan["env"]["A"], plan["env"]["B"]
        self.assertEqual(b, a | {"STRATA_MTP_ATTN_LIVE_CHUNKS": "1"})
        self.assertEqual(a["STRATA_MTP_BATCH"], "0")
        for cmd in plan["commands"].values():
            for flag, expected in (("--mtp-window", "32768"), ("--mtp-max-t", "3"),
                                   ("--suffix-draft", "0"), ("--pipeline-windows", "0")):
                self.assertEqual(cmd[cmd.index(flag) + 1], expected)
        marker = "strata mtp: live attention chunks mode=1 cap=32768 groups=120 heads=2 completed=10 ineligible=0"
        totals = dict(rounds=6, drafts=10, width=3)
        self.assertEqual(bench.mtp_live_attention_evidence(marker, "B", totals)["completed"], 10)
        reference = marker.replace("mode=1", "mode=0")
        self.assertEqual(bench.mtp_live_attention_evidence(reference, "A", totals)["completed"], 10)
        for partial in (dict(totals, drafts=9), dict(totals, rounds=7), dict(totals, width=5)):
            with self.assertRaises(ValueError):
                bench.mtp_live_attention_evidence(marker, "B", partial)
        for bad in ("", marker + "\n" + marker, marker.replace("cap=32768", "cap=8192"),
                    marker.replace("heads=2", "heads=1"), marker.replace("completed=10", "completed=0"),
                    marker.replace("ineligible=0", "ineligible=1"), marker.replace("groups=120", "groups=119")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench.mtp_live_attention_evidence(bad, "B", totals)

    def test_qsa_wide_masks_requires_completed_matching_wide_decode_only(self):
        arm = "qsa-wide-masks"
        args, _ = self.setup_inplace(95324)
        opts = (*args, "--arm", arm, "--expert-cache-slots", "40",
                "--decode-wall-receipt", "--max-context", "262144", "--dry-run")
        self.paths["tokens"].write_text("2 " * 131071)
        self.assertNotEqual(self.run_bench(*opts), 0)
        self.assertIn("131072", self.stderr.getvalue())
        self.paths["tokens"].write_text("2 " * 131072)
        self.assertEqual(self.run_bench(*opts), 0, self.stderr.getvalue())
        plan = json.loads(self.stdout.getvalue())
        self.assertEqual(plan["env"]["B"], plan["env"]["A"] | {"STRATA_VERIFY_QSA_WIDE_MASKS": "1"})
        self.assertEqual(plan["env"]["A"]["STRATA_QSA_WIDE_MASKS"], "0")
        self.assertTrue(all("--mtp" not in cmd for cmd in plan["commands"].values()))
        receipt = "strata verify: QSA wide masks mode=1 rows=1 layers=10 pitch=65538"
        self.assertEqual(bench.qsa_wide_masks_evidence(receipt, "B", 262144)["pitch"], 65538)
        for bad in ("", receipt + "\n" + receipt, receipt.replace("65538", "33792"),
                    receipt.replace("mode=1", "mode=unobserved"), receipt.replace("rows=1", "rows=3"),
                    receipt.replace("layers=10", "layers=9"), receipt.replace("mode=1", "mode=0")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench.qsa_wide_masks_evidence(bad, "B", 262144)

    def test_shared_pfg_cli_pins_assets_and_fresh_8k_context(self):
        args, _ = self.setup_inplace(95324)
        opts = (*args, "--arm", "pf-shared-pfg-padded", "--expert-cache-slots", "40", "--dry-run")
        self.paths["tokens"].write_text("2 " * 8192)
        self.assertNotEqual(self.run_bench(*opts), 0)
        self.assertIn("exactly 8193", self.stderr.getvalue())
        self.paths["tokens"].write_text("2 " * 8193)
        self.assertEqual(self.run_bench(*opts), 0, self.stderr.getvalue())
        plan = json.loads(self.stdout.getvalue())
        for cmd in plan["commands"].values():
            self.assertEqual(cmd[cmd.index("--prefill") + 1], "8192")
            self.assertNotIn("--mtp", cmd)
        self.assertEqual(plan["env"]["A"]["STRATA_PF_PAD"], "1")

    def test_shared_pfg_requires_all_layers_and_the_same_s23_layout(self):
        prefix = "strata prefill: gfx1101 shared PFG"
        for mode in (0, 1):
            for pad, stride in ((0, 2048), (1, 2112)):
                lines = [f"{prefix} mode={mode} layer={i} pos=0 rows=8192 stride={stride}"
                         for i in range(40)]
                text = "strata prefill: KV comparison chunks=8192\n" + "\n".join(lines)
                self.assertEqual(bench.shared_pfg_evidence(text, "AB"[mode], pad, 8193), [8192])
                for corrupt in (text.replace(lines[18], lines[19]), text.replace(lines[18], ""),
                                text.replace("pos=0", "pos=64", 1), text.replace(f"stride={stride}", "stride=4", 1),
                                text + "\n" + prefix, text.replace("chunks=8192", "chunks=4096,4096"),
                                text.replace(f"mode={mode}", f"mode={1-mode}", 1)):
                    with self.subTest(mode=mode, pad=pad), self.assertRaises(ValueError):
                        bench.shared_pfg_evidence(corrupt, "AB"[mode], pad, 8193)
        for arm, pad in (("pf-shared-pfg", "0"), ("pf-shared-pfg-padded", "1")):
            a, b = bench.arm_env(arm)
            self.assertEqual(b, a | {"STRATA_PF_SHARED_PFG": "1"})
            self.assertEqual(a["STRATA_PF_PAD"], pad)
            self.assertEqual(a["STRATA_PF_GEMM"], "1")

    def test_source_counters_accept_all_three_native_t4_proposals(self):
        totals = dict(rounds=3, width=4, drafts=6, accepted=3)
        self.assertEqual(bench.mode_evidence("accepted per round 0:2 1:0 2:0 3:1", totals, 6, False,
                                            quality=False, suffix_disabled=True)["draft_sources"]["mtp"],
                         dict(offered=6, accepted=3))
        with self.assertRaisesRegex(ValueError, "inconsistent MTP drafts"):
            bench.mode_evidence("accepted per round 0:2 1:0 2:0 3:1",
                                dict(totals, drafts=7), 6, False, quality=False, suffix_disabled=True)
        with self.assertRaisesRegex(ValueError, "inconsistent MTP drafts"):
            bench.mode_evidence("accepted per round 0:2 1:0 2:0 3:1 4:0\nsuffix drafts 0 windows, drafts accepted 0 of 0",
                                dict(totals, width=5), 6, False, quality=False)

    def test_unused_draft_probability_requires_actual_t4_proposals(self):
        arm = "mtp-unused-prob"
        a = "strata mtp: unused probability mode=0 rows=95324 neural=27"
        b = a.replace("mode=0", "mode=1")
        totals = {"rounds": 10, "width": 4, "drafts": 27, "accepted": 8}
        read = lambda side, diag: bench.unused_draft_probability_evidence(diag, side, totals)
        self.assertEqual(read("A", a), read("B", b))
        for side, diag in (("A", b), ("B", b.replace("95324", "95325")), ("B", b.replace("27", "26")),
                           ("B", b + "\n" + b), ("B", "")):
            with self.assertRaises(ValueError):
                read(side, diag)
        ea, eb = bench.arm_env(arm)
        self.assertEqual(eb, ea | {"STRATA_MTP_SKIP_UNUSED_PROB": "1"})
        self.assertEqual(ea["STRATA_MTP_ID_ONLY"], "0")
        self.assertIn(arm, bench.ISOLATED_MTP_ARMS)

    def test_ple_key_reuse_receipts_do_not_credit_missing_or_cold_chunks(self):
        base = "strata prefill: KV comparison chunks=8192,8191\n"
        line = "strata prefill: PLE key reuse mode={mode} row0={row0} rows={rows} cache={cache} bigram={big} trigram={tri}"
        inputs = ((0, 8192), (8192, 8191))
        a = [line.format(mode=0, row0=pos, rows=n, cache=0, big=0, tri=0) for pos, n in inputs]
        b = [line.format(mode=1, row0=pos, rows=n, cache=n, big=5000, tri=4000) for pos, n in inputs]
        cold = [line.format(mode=1, row0=pos, rows=n, cache=512, big=32, tri=1) for pos, n in inputs]
        read = lambda side, rows: bench.ple_key_reuse_evidence(base + "\n".join(rows), side, 16384)
        ax, bx = read("A", a), read("B", b)
        self.assertEqual(ax["chunks"], bx["chunks"])
        self.assertEqual(bx["saved_mod_reductions"], 8 * 2 * (5000 + 4000))
        self.assertEqual(read("B", [b[0], cold[1]])["cache_rows"], 8192 + 512)
        for bad in (b[:-1], [b[0], b[0]], [b[0].replace("bigram=5000", "bigram=8192"), b[1]], cold,
                    [v.replace("bigram=5000 trigram=4000", "bigram=0 trigram=0") for v in b]):
            with self.assertRaises(ValueError):
                read("B", bad)
        self.assertRaises(ValueError, read, "A", [a[0].replace("bigram=0", "bigram=1"), a[1]])

    def test_gdn_replay_prefix_requires_recorded_windows_and_matched_commits(self):
        arm = "gdn-replay-prefix"
        commits = "strata GDN: recorded-factor multi-row decode commits=6"
        replay = "strata GDN: replayed-prefix multi-row decode windows=6 rows=11"
        totals = dict(width=3, rounds=8, drafts=11)
        evidence = bench.gdn_replay_prefix_evidence
        a = evidence(commits, "A", totals)
        b = evidence(commits + "\n" + replay, "B", totals)
        self.assertEqual(a, dict(commits=6, replayed_windows=0, replayed_rows=0))
        self.assertEqual(b, dict(commits=6, replayed_windows=6, replayed_rows=11))
        for side, diag in (("A", commits + "\n" + replay), ("A", ""), ("B", commits), ("B", replay),
                           ("B", commits + "\n" + replay.replace("windows=6", "windows=5")),
                           ("B", commits + "\n" + replay.replace("rows=11", "rows=13")),
                           ("B", commits + "\n" + replay.replace("rows=11", "rows=5")),
                           ("B", commits + "\n" + replay.replace("rows=11", "rows=10")),
                           ("A", commits.replace("=6", "=5")),
                           ("B", commits + "\n" + replay + "\n" + replay),
                           ("B", commits.replace("=6", "=0"))):
            with self.subTest(side=side, diag=diag):
                with self.assertRaises(ValueError):
                    evidence(diag, side, totals)
        common = dict(speculation=totals, accepted_per_round=[1, 2, 5], draft_sources={})
        bench.candidate_pair(arm, common | {"gdn_replay_prefix": a}, common | {"gdn_replay_prefix": b})
        with self.assertRaises(ValueError):
            bench.candidate_pair(arm, common | {"gdn_replay_prefix": a},
                                 common | {"gdn_replay_prefix": b | {"commits": 5}})
        env_a, env_b = bench.arm_env(arm)
        self.assertEqual(env_b, env_a | {"STRATA_GDN_REPLAY_PREFIX": "1"})
        self.assertEqual(env_a["STRATA_GDN_REPLAY_PREFIX"], "0")
        self.assertEqual(env_a["STRATA_GDN_COMMIT_FACTORS"], "1")

    def test_gdn_quality_audits_even_the_rows_rejected_by_the_verifier(self):
        a = self.paths["out"]
        b = a.with_name("candidate.logs")
        magic = 0x53474F4C
        dump = (struct.pack("<4iqf", magic, 1, 1, 0, 4, .5)
                + struct.pack("<4iq2f", magic, 2, 1, 1, 5, 1., 2.))
        totals = dict(rounds=2, width=3, accepted=0, drafts=1)
        a.write_bytes(dump)
        b.write_bytes(dump)
        def compare(stamps):
            return bench.quality_pair_logits((a, b), stamps, 4, 2, 1, (totals, totals),
                                             exact=True, audit_all=True)
        before = (bench.input_stamp(a), bench.input_stamp(b))
        self.assertEqual(compare(before), ([0., 0.], hashlib.sha256(dump).hexdigest()))
        b.write_bytes(dump[:-4] + struct.pack("<f", 3.))
        self.assertEqual(list(bench.committed(a, 4, 2, 1, totals)),
                         list(bench.committed(b, 4, 2, 1, totals)))
        with self.assertRaisesRegex(ValueError, "LOGS changed"):
            compare(before)
        with self.assertRaisesRegex(ValueError, "including rejected"):
            compare((bench.input_stamp(a), bench.input_stamp(b)))

    def test_committed_one_pass_digests_complete_raw_windows(self):
        p = self.paths["out"]
        vocab, magic = 65000, 0x53474F4C
        a, b, c = (struct.pack("<f", x) * vocab for x in (-0.0, 1.0, 2.0))
        data = struct.pack("<4iq", magic, 1, vocab, 0, 5) + a
        data += struct.pack("<4iq", magic, 2, vocab, 1, 6) + b + c
        totals = dict(rounds=2, width=3, accepted=0, drafts=1)
        for raw in (data, data[:-4] + struct.pack("<f", 7.0)):
            p.write_bytes(raw)
            digest = hashlib.sha256()
            rows = list(bench.committed(p, 5, 2, vocab, totals, digest=digest))
            self.assertEqual([x.tobytes() for x in rows], [a, b])
            self.assertEqual(digest.hexdigest(), hashlib.sha256(raw).hexdigest())
        for truncated in (data[:-1], data[:-4], data + b"partial"):
            p.write_bytes(truncated)
            with self.assertRaises((ValueError, struct.error)):
                list(bench.committed(p, 5, 2, vocab, totals, digest=hashlib.sha256()))

    def test_layer_major_qsa_steps_receipt_requires_real_matched_super_schedule(self):
        p = "strata prefill: layer-major QSA steps "
        a = p + "reuse=0 layers=10 supers=1 chunks=2 rows=32767 writes=20 bytes=5242720 cap=32768 vram=1"
        b = p + "reuse=1 layers=10 supers=1 chunks=2 rows=32767 writes=1 bytes=524272 cap=32768 vram=1"
        self.assertEqual(bench.lm_qsa_steps(a, "A", 32768), bench.lm_qsa_steps(b, "B", 32768))
        for bad in (b.replace("524272", "524271"), b.replace("layers=10", "layers=9"),
                    b.replace("writes=1", "writes=2"), b.replace("rows=32767", "rows=32766"),
                    b + "\n" + b, b.replace("reuse=1", "reuse=0"), b.replace("chunks=2", "chunks=0"),
                    b.replace("vram=1","vram=0"), b.replace("cap=32768","cap=16384")):
            with self.assertRaises(ValueError):
                bench.lm_qsa_steps(bad, "B", 32768)
        with self.assertRaises(ValueError):
            bench.lm_qsa_steps(a.replace("writes=20", "writes=2"), "A", 32768)

    def test_compact_hc_rejects_mirror_fallback_or_wrong_residency(self):
        arm = "hc-up-compact-q8"
        prepared = ("strata HC Up compact Q8: prepared 80 matrices, omitted 335544320 canonical bytes, "
                    "resident 178257920 bytes, prefill view 4194304 bytes")
        marker = "strata HC Up exact Q8: gfx1101 2048x256 T=1"
        restore = "strata HC Up compact Q8: prefill BF16 restore"
        valid = "\n".join((prepared, restore, marker))
        self.assertTrue(bench.measured_candidate_dispatch(arm, "B", valid, 95324))
        self.assertTrue(bench.measured_candidate_dispatch(arm, "B", "\n".join((prepared, marker, restore)), 95324))
        for diag in ("", marker, prepared, prepared + "\n" + marker, valid + "\n" + marker,
                     valid.replace("335544320","335544319"),
                     valid.replace("4194304","0"),
                     valid.replace(prepared, "strata HC Up exact Q8: prepared 80 matrices, +178257920 bytes residency"),
                     valid + "\nstrata HC Up compact Q8: inactive: mismatched"):
            with self.assertRaises(ValueError):
                bench.measured_candidate_dispatch(arm, "B", diag, 95324)
        with self.assertRaises(ValueError):
            bench.measured_candidate_dispatch(arm, "A", valid, 95324)
        opts, _ = self.setup_inplace(95324)
        self.assertNotEqual(self.run_bench(*opts, "--dry-run", "--arm", arm), 0)
        self.assertIn("--expert-cache-slots", self.stderr.getvalue())
        self.assertEqual(self.run_bench(*opts, "--dry-run", "--arm", arm,
                                        "--expert-cache-slots", "4000"), 0, self.stderr.getvalue())
        plan = json.loads(self.stdout.getvalue())
        self.assertEqual(plan["commands"]["A"], plan["commands"]["B"])
        self.assertEqual(plan["env"]["B"], plan["env"]["A"] | {"STRATA_HC_EXACT_Q8_COMPACT": "1"})
        self.assertEqual(plan["env"]["A"]["STRATA_HC_EXACT_Q8"], "0")
        for cmd in plan["commands"].values():
            self.assertNotIn("--mtp", cmd)
            self.assertEqual(cmd[cmd.index("--mtp-max-t") + 1], "1")

    def test_exact_hc_up_requires_residency_dispatch_and_fixed_experts(self):
        arm = "hc-up-exact-q8"
        marker = "strata HC Up exact Q8: gfx1101 2048x256 T=1"
        prepared = "strata HC Up exact Q8: prepared 80 matrices, +178257920 bytes residency"
        valid = prepared + "\n" + marker
        self.assertFalse(bench.measured_candidate_dispatch(arm, "A", "", 95324))
        self.assertTrue(bench.measured_candidate_dispatch(arm, "B", valid, 95324))
        for side, diag in (("A",valid), ("B",prepared), ("B",marker), ("B",valid + "\n" + marker),
                           ("B",valid.replace("T=1","T=2")),
                           ("B",valid.replace("178257920","178257919")),
                           ("B",valid + "\nstrata HC Up exact Q8: inactive: mismatched")):
            with self.assertRaises(ValueError):
                bench.measured_candidate_dispatch(arm, side, diag, 95324)
        opts, _ = self.setup_inplace(95324)
        self.assertNotEqual(self.run_bench(*opts, "--dry-run", "--arm", arm), 0)
        self.assertIn("--expert-cache-slots", self.stderr.getvalue())
        self.assertEqual(self.run_bench(*opts, "--dry-run", "--arm", arm,
                                        "--expert-cache-slots", "4000"), 0, self.stderr.getvalue())
        plan = json.loads(self.stdout.getvalue())
        self.assertEqual(plan["commands"]["A"], plan["commands"]["B"])
        self.assertEqual(plan["env"]["B"], plan["env"]["A"] | {"STRATA_HC_EXACT_Q8": "1"})
        for cmd in plan["commands"].values():
            self.assertNotIn("--mtp", cmd)
            self.assertEqual(cmd[cmd.index("--mtp-max-t") + 1], "1")

    def test_r6_arms_need_the_real_route(self):
        baseline = "strata prefill: gfx1101 GDN register L2 active=0 T=8192 C=8192 HK=16 HV=32"
        candidate = baseline.replace("active=0", "active=1")
        for arm, flag, a, b in (
            ("hc-up-pair", "RDNA_GR_UP_PAIR", "", "strata HC Up pair: gfx1101 2048x256 UC32 T=1"),
            ("mtp-direct-rows", "MTP_DIRECT_ROWS", "", "strata mtp: direct residual rows"),
            ("gdn-register-l2", "PF_GDN_REG_L2", baseline, candidate),
        ):
            with self.subTest(arm=arm):
                env_a, env_b = bench.arm_env(arm)
                self.assertEqual(env_b, env_a | {"STRATA_" + flag: "1"})
                bench.measured_candidate_dispatch(arm, "A", a, 95324)
                self.assertTrue(bench.measured_candidate_dispatch(arm, "B", b, 95324))
                for diag in (a, b + "\n" + b, b + " (configured only)"):
                    with self.assertRaises(ValueError):
                        bench.measured_candidate_dispatch(arm, "B", diag, 95324)
        with self.assertRaises(ValueError):
            bench.measured_candidate_dispatch("gdn-register-l2", "B", candidate.replace("T=8192", "T=4095"), 95324)
        with self.assertRaises(ValueError):
            bench.candidate_pair("gdn-register-l2",
                                 {"gdn_conv_schedule": [8192, 8192]},
                                 {"gdn_conv_schedule": [4096, 4096, 8192]})
        hist = dict(speculation={"rounds": 8}, accepted_per_round=[7, 1, 0], draft_sources={})
        bench.candidate_pair("mtp-direct-rows", hist, hist)
        with self.assertRaises(ValueError):
            bench.candidate_pair("mtp-direct-rows", hist, dict(hist, accepted_per_round=[6, 2, 0]))

    def run_bench(self, *args):
        with patch.object(bench, "swap", return_value=(0, 0, 0)):
            return bench.main(self.args + list(args))

    def setup_inplace(self, draft_count=4):
        p = self.paths
        pack = p["pack"]
        p["native"].rename(p["native"].with_name("heretic-iq3xxs-trunk40.gguf"))
        native = p["native"].with_name("heretic-iq3xxs-trunk40.gguf")
        (pack / "experts.bin").unlink()
        (pack / "experts.bin.src.json").unlink()
        (pack / "conversions.json").unlink()
        (p["mtp"] / "experts.txt").write_text("format native\ngu_type 12\nd_type 12\n")
        names = [f"blk.{i}.ffn_{role}_exps.weight" for i in range(40)
                 for role in ("gate", "up", "down")]
        header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(names) + 1, 0))
        block_bytes, physical_experts = 98 * 256, 2
        extent = block_bytes * physical_experts
        stride = (extent + 31) & ~31
        for i, name in enumerate(names):
            header += struct.pack("<Q", len(name)) + name.encode()
            header += struct.pack("<IQQQIQ", 3, 256, 256, physical_experts, 18, i * stride)
        name = b"output.weight"
        vocab_rows = 248320 if draft_count == 95324 else 4
        if vocab_rows != 4:
            p["vocab"].write_bytes(struct.pack(f"<{draft_count}i", *range(draft_count)))
            dense_index = pack / "index.txt"
            dense_index.write_text(dense_index.read_text().replace(" 1024 4 ", f" 1024 {vocab_rows} "))
        header += struct.pack("<Q", len(name)) + name + struct.pack("<IQQIQ", 2, 256, vocab_rows, 14, len(names) * stride)
        data_start = (len(header) + 31) & ~31
        native.write_bytes(header + bytes(data_start - len(header) + len(names) * stride + 1024))
        index = pack / "native_experts.txt"
        index.write_text("".join(
            f"{i} 18 18 {i * 3 * extent} {3 * block_bytes} "
            + " ".join(str(data_start + (i * 3 + j) * stride) for j in range(3)) + "\n"
            for i in range(40)))
        receipt = native.parent / "actual-assets.json"
        files = [native, p["ple"], p["profile"], p["vocab"], index, pack / "index.txt", pack / "dense.bin",
                 *(p["mtp"] / f for f in ("dense.txt", "dense.bin", "experts.txt", "experts.bin"))]
        def repin():
            receipt.write_text(json.dumps({"inputs_sha256": {
                f.relative_to(native.parent).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}))
        repin()
        return ("--native", str(native), "--inplace-receipt", str(receipt), "--receipt-root", str(native.parent),
                "--mtp-expert-layout", "q4-k"), repin

    def test_suite_preflights_reuse_verified_layout_without_reusing_case_controls(self):
        opts, repin = self.setup_inplace()
        base = self.args + list(opts) + ["--dry-run"]
        a = bench.parse_args(base + ["--arm", "commit-split"])
        b = bench.parse_args(base + ["--arm", "q6k"])
        monitored = {a.pack / "native_experts.txt", a.pack / "index.txt",
                     a.mtp / "experts.txt", a.inplace_receipt}
        reads = {p: 0 for p in monitored}
        direct = Path.read_text

        def read_text(path, *args, **kwargs):
            if path in reads:
                reads[path] += 1
            return direct(path, *args, **kwargs)

        header, digest, prompts = {}, {}, {}
        def run(args):
            return bench.run(args, header_cache=header, hash_cache=digest, prompt_cache=prompts)

        with patch.object(Path, "read_text", read_text):
            a_report, _ = run(a)
            b_report, _ = run(b)
        self.assertEqual(set(reads.values()), {1}, reads)
        self.assertEqual(a_report["inputs"], b_report["inputs"])
        self.assertNotEqual(a_report["env"], b_report["env"])

        # Even a fresh, correctly regenerated digest does not make an old
        # in-process plan valid. Preserve mtime to exercise inode/ctime pinning.
        index = a.pack / "native_experts.txt"
        orig = index.stat()
        index.write_text(index.read_text().replace("0 18 18 ", "0 21 18 ", 1))
        os.utime(index, ns=(orig.st_atime_ns, orig.st_mtime_ns))
        repin()
        with self.assertRaisesRegex(ValueError, "changed during suite"):
            run(b)
        with self.assertRaisesRegex(ValueError, "index/type mismatch"):
            bench.run(b)

    def test_equal_normal_logits_do_not_iterate_python_floats(self):
        class NoIteration(array.array):
            def __iter__(self):
                raise AssertionError("normal equal FP32 row used the slow scalar path")
        row = NoIteration("f", [-1.25, -0.0, 0.0, 0.125, 4.0])
        other = NoIteration("f")
        other.frombytes(row.tobytes())
        self.assertEqual(bench.quality_kl(row, other, True), 0.0)

    def test_retained_stdout_validates_echo_once_without_scanning_it_as_counters(self):
        prompt = list(range(248_320)) * 4
        _, echo = bench.prompt_identity(prompt, keep_echo=True)
        text = "before the echo\nprompt :" + "".join(echo) + "\nafter the echo\n"
        with patch.object(bench, "parse_counters", return_value=("ids", "metrics")) as counters, \
             patch.object(bench, "prompt_echo_matches", side_effect=AssertionError("canonical echo parsed again")):
            self.assertEqual(bench.parse(text, prompt, 12, echo=echo), ("ids", "metrics"))
            counters.assert_called_once_with("before the echo\n\nafter the echo\n", len(prompt), 12)
        compact = "left\nprompt :   1\t2 3  \r\nright\n"
        with patch.object(bench, "parse_counters", return_value=None) as counters:
            bench.parse(compact, [1, 2, 3], 12, echo=bench.prompt_identity([1, 2, 3], keep_echo=True)[1])
            counters.assert_called_once_with("left\n\nright\n", 3, 12)
        for bad in (text + "prompt : 1 2\n", text.replace("248319", "248318", 1),
                    text.replace("prompt :", "different prompt :", 1)):
            with self.assertRaisesRegex(ValueError, "prompt"):
                bench.parse(bad, prompt, 12, echo=echo)

    def test_quality_word_gate_keeps_signed_zero_and_all_nonfinite_classes(self):
        def floats(*words):
            row = array.array("f")
            row.frombytes(struct.pack(f"={len(words)}I", *words))
            return row

        finite = [0, 0x80000000, 0x7f7fffff, 0xff7fffff, 1, 0x807fffff]
        self.assertEqual(bench.quality_kl(floats(*finite), floats(*finite), True), 0.0)
        for word in (0x7f800000, 0xff800000, 0x7f800001, 0xffbfffff, 0x7fc00000, 0xffffffff):
            with self.subTest(word=f"{word:08x}"), self.assertRaisesRegex(ValueError, "non-finite"):
                bad = floats(*finite, word)
                bench.quality_kl(bad, bad, True)
        with self.assertRaisesRegex(ValueError, "exact-path comparison"):
            bench.quality_kl(floats(0), floats(0x80000000), True)
        self.assertEqual(bench.quality_kl(floats(0), floats(0x80000000), False), 0.0)

    def test_direct_mtp_dry_run_keeps_native_layout_and_isolates_neural_draft(self):
        args, _ = self.setup_inplace(95324)
        self.assertEqual(self.run_bench(*args, "--dry-run", "--arm", "mtp-direct-rows",
                                        "--max-new", "8", "--session3-controls"), 0, self.stderr.getvalue())
        plan = json.loads(self.stdout.getvalue())
        for cmd in plan["commands"].values():
            for flag, value in (("--lookup-max-t", "0"), ("--suffix-draft", "0"),
                                ("--mtp-max-t", "3"), ("--spec", "3")):
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
            self.assertIn("--mtp-draft-vocab", cmd)
            self.assertNotIn("--mtp-q4", cmd)

    def test_fixed_t3_modes_need_no_confidence_and_verified_dispatch(self):
        args, _ = self.setup_inplace(95324)
        for arm, key in (("mtp-id-only", "MTP_ID_ONLY"), ("mtp-tail-relay", "MTP_TAIL_RELAY")):
            with self.subTest(arm=arm):
                options = (*args, "--dry-run", "--arm", arm, "--max-new", "8", "--session3-controls")
                self.assertNotEqual(self.run_bench(*options, "--decode-bin-tokens", "8"), 0)
                self.stdout.seek(0)
                self.stdout.truncate()
                self.assertEqual(self.run_bench(*options), 0, self.stderr.getvalue())
                plan = json.loads(self.stdout.getvalue())
                self.assertEqual(plan["env"]["A"] | {"STRATA_" + key: "1"}, plan["env"]["B"])
                for cmd in plan["commands"].values():
                    for flag, value in (("--lookup-max-t", "0"), ("--suffix-draft", "0"),
                                        ("--mtp-max-t", "3"), ("--spec", "3")):
                        self.assertEqual(cmd[cmd.index(flag) + 1], value)
                    self.assertNotIn("--mtp-q4", cmd)
        ids = "strata mtp fixed T3: ids rows=95324 neural=10 probes=0 relays=0 accepted=0"
        relay = "strata mtp fixed T3: relay rows=95324 neural=7 probes=4 relays=3 accepted=2"
        totals = dict(rounds=6, drafts=10, accepted=6)
        for arm, line in (("mtp-id-only", ids), ("mtp-tail-relay", relay)):
            evidence = bench.fixed_t3_evidence(arm, "B", line, totals, timed=True)
            self.assertEqual(evidence["neural"] + evidence["relays"], 10)
            for invalid in ("", line + "\n" + line, line.replace("95324", "48000"),
                            line.replace("accepted=", "accepted=9"), line + " configured",
                            line.replace("neural=", "neural=9"), line.replace("probes=", "probes=9")):
                with self.assertRaises(ValueError):
                    bench.fixed_t3_evidence(arm, "B", invalid, totals, timed=True)
            with self.assertRaises(ValueError):
                bench.fixed_t3_evidence(arm, "A", line, totals, timed=True)
        miss = ids.replace("ids", "relay")
        bench.fixed_t3_evidence("mtp-tail-relay", "B", miss, totals, timed=False)
        with self.assertRaises(ValueError):
            bench.fixed_t3_evidence("mtp-tail-relay", "B", miss, totals, timed=True)

    def test_measured_inplace_assets_without_packed_experts(self):
        args, _ = self.setup_inplace()
        self.assertEqual(self.run_bench(*args, "--dry-run", "--session3-controls"), 0, self.stderr.getvalue())
        plan = json.loads(self.stdout.getvalue())
        for side in "AB":
            cmd = plan["commands"][side]
            self.assertEqual(cmd[cmd.index("--vram-reserve-mib") + 1], "64")
            self.assertEqual(cmd[cmd.index("--pcie-frac") + 1], "1")
            self.assertEqual(cmd[cmd.index("--suffix-draft") + 1], "0")
            self.assertEqual(plan["env"][side]["STRATA_VRAM_FIT_MODE"], "cap")
            self.assertEqual(plan["env"][side]["STRATA_HIP_GRAPH"], "1")
            self.assertEqual(plan["env"][side]["STRATA_VERIFY_DEVICE_HITS"], "1")
        self.assertEqual(plan["asset_layout"], "native-gguf-in-place")
        self.assertEqual(plan["mtp_expert_layout"], "Q4_K/Q4_K")

    def test_inplace_rejects_override_mismatched_hash_and_bad_offset(self):
        args, repin = self.setup_inplace()
        p = self.paths
        override = p["pack"] / "experts.bin"
        override.symlink_to(p["pack"] / "missing")
        self.assertEqual(self.run_bench(*args, "--dry-run"), 1)
        self.assertIn("packed expert override", self.stderr.getvalue())
        override.unlink()
        dense = p["pack"] / "dense.bin"
        dense.write_bytes(b"y")
        self.assertEqual(self.run_bench(*args, "--dry-run"), 1)
        self.assertIn("receipt digest mismatch", self.stderr.getvalue())
        index = p["pack"] / "native_experts.txt"
        rows = index.read_text().splitlines()
        first = rows[0].split()
        first[5] = str(int(first[5]) + 32)
        index.write_text(" ".join(first) + "\n" + "\n".join(rows[1:]) + "\n")
        repin()
        self.assertEqual(self.run_bench(*args, "--dry-run"), 1)
        self.assertIn("index/offset mismatch", self.stderr.getvalue())

    def test_candidate_pairs_reject_schedule_or_acceptance_drift(self):
        baseline = ("strata prefill: h11p short B staging (65536 routed rows, gate/up 18, down 21)\n"
                    "strata prefill: KV comparison chunks=8192")
        h11 = bench.h11p_schedule(baseline, 8193)
        self.assertEqual(h11, {"first_short_b": [65536, 18, 21], "chunks": [8192]})
        with self.assertRaises(ValueError):
            bench.h11p_schedule(baseline.replace("h11p short B staging", "h11p IQ3 wide"), 8193)
        actual = bench.h11p_schedule(baseline.replace("8192", "4096,4096"), 8193)
        with self.assertRaisesRegex(ValueError, "unmatched H11P"):
            bench.candidate_pair("h11p-iq3-wide", {"h11p_schedule": h11}, {"h11p_schedule": actual})
        metrics = {"speculation": {"rounds": 8}, "accepted_per_round": [7, 0, 1], "draft_sources": {"mtp": 8}}
        bench.candidate_pair("mtp-q4-ordered", metrics, metrics)
        with self.assertRaisesRegex(ValueError, "acceptance distribution"):
            bench.candidate_pair("mtp-q4-ordered", metrics, dict(metrics, accepted_per_round=[6, 2, 0]))

    def test_sparse_hash_reads_and_parallel_receipt_keep_identity(self):
        tail = self.paths["native"].with_name("tail")
        for size in (0, 5, 262144, 262155, 1048597):
            data = (b"0123456789" * (size // 10 + 1))[:size]
            tail.write_bytes(data)
            self.assertEqual(bench.sha(tail), hashlib.sha256(data).hexdigest())
        args, _ = self.setup_inplace()
        native, ple = Path(args[1]), self.paths["ple"]
        base = bench.parse_args(self.args + list(args) + ["--dry-run"])
        plan, _ = bench.run(base)
        base.parallel_input_hash = True
        rendezvous = threading.Barrier(2, timeout=5)
        seen = []
        def measured(path):
            if path in (native, ple):
                seen.append(path)
                rendezvous.wait()
            return hashlib.sha256(path.read_bytes()).hexdigest()
        with patch.object(bench, "sha", side_effect=measured):
            optimized, _ = bench.run(base)
        self.assertCountEqual(seen, (native, ple))
        self.assertEqual(optimized.pop("parallel_input_hash"), True)
        self.assertEqual(plan, optimized)
        def changed(path):
            value = hashlib.sha256(path.read_bytes()).hexdigest()
            if path == native:
                tail.write_bytes(native.read_bytes())
                tail.replace(native)
            return value
        with patch.object(bench, "sha", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "input changed"):
                bench.run(base, hash_cache={})
        ple.write_bytes(ple.read_bytes()[:-1] + b"x")
        with self.assertRaisesRegex(ValueError, "receipt digest mismatch"):
            bench.run(base)

    def test_gguf_header_cache_retains_no_tokenizer_and_rechecks_stamps(self):
        native = self.paths["native"]
        key = b"tokenizer.ggml.tokens"
        data = native.read_bytes()
        native.write_bytes(data[:16] + struct.pack("<QQ", 1, len(key)) + key +
                           struct.pack("<IIQQ", 9, 8, 1, 3) + b"abc" + data[24:])
        stamp, cache = bench.input_stamp(native), {}
        first = bench.gguf_header(native, stamp, cache)
        self.assertNotIn(key.decode(), first.metadata)
        self.assertEqual(first.tensors, bench.GGUFFile(native).tensors)
        with patch.object(bench, "GGUFFile", side_effect=AssertionError("reparse")):
            self.assertIs(bench.gguf_header(native, stamp, cache), first)
        other = native.with_name("other")
        other.write_bytes(native.read_bytes())
        other.replace(native)
        for observed in (stamp, bench.input_stamp(native)):
            with self.assertRaisesRegex(ValueError, "input changed"):
                bench.gguf_header(native, observed, cache)

    def test_vram_window_fallback_rejected_despite_nominal_width(self):
        path = self.paths["binary"]
        path.write_text(path.read_text() + """
if "STRATA_LOGITS_DUMP" not in os.environ:
    print("strata generate: not enough VRAM left for a 5-token verify window: windows are 2 tokens at most from here", file=sys.stderr)
""")
        self.assertEqual(self.run_bench(), 1)
        self.assertIn("verify window", self.stderr.getvalue())

    def test_rejects_mtp_mismatch_at_launch(self):
        args, _ = self.setup_inplace()
        path = self.paths["binary"]
        original = path.read_text()
        self.assertEqual(self.run_bench(*args), 1)
        self.assertIn("GGUF-in-place expert route not confirmed", self.stderr.getvalue())
        original += "\nprint('strata generate: experts via mmap (--mmap-experts; the GGUF shards in place, no experts.bin)', file=sys.stderr)\n"
        path.write_text(original)
        self.assertEqual(self.run_bench(*args, "--out", str(path.parent / "bad-mtp")), 1)
        self.assertIn("MTP expert layout not confirmed", self.stderr.getvalue())
        path.write_text(original + "\nprint('strata mtp: draft layer loaded (native Q4_K/Q4_K), 200 MiB', file=sys.stderr)\n")
        self.assertEqual(self.run_bench(*args, "--out", str(path.parent / "good")), 0, self.stderr.getvalue())
        matched = ("--session3-controls", "--out", str(path.parent / "matched"))
        self.assertEqual(self.run_bench(*args, *matched), 1)
        self.assertIn("cap-aware cache route did not run", self.stderr.getvalue())
        code = path.read_text().replace("rounds of 5", "rounds of 3")
        code += "\nprint('strata generate: cap-aware cache room 9600 MiB after 32 MiB pending', file=sys.stderr)\n"
        code += """
slots = 4000
print(f'strata generate: expert cache {slots} slots, 9.00 GiB of VRAM; policy is', file=sys.stderr)
print(f'strata generate: pre-filled {slots} of {slots} slots from the profile in 0.1 s (4000 MB/s); slot 0 verified', file=sys.stderr)
print(f'strata generate: resident RAM mode: 1.00 GiB of experts in RAM (locked), {slots} in the GPU cache; adaptive swaps exchange them with the GPU cache (no file reads)', file=sys.stderr)
"""
        for name, bad in (
            ("retry", code + "print('strata generate: only 1 MiB free; shrinking the expert cache', file=sys.stderr)"),
            ("summary", code + "print('strata generate: expert cache: 4000 slots (9.00 GiB) after 2 smaller tries - a bigger page file lets it use more of the free VRAM', file=sys.stderr)"),
            ("drift", code.replace("slots = 4000", "slots = 4000 if 'STRATA_LOGITS_DUMP' in os.environ else 3960")),
            ("missing", code.replace("pre-filled", "missing")),
            ("malformed-fill", code.replace("(4000 MB/s); slot 0 verified", "UNVERIFIED")),
        ):
            with self.subTest(name=name):
                path.write_text(bad)
                self.assertEqual(self.run_bench(*args, "--session3-controls", "--out", str(path.parent / name)), 1)
        path.write_text(code)
        self.assertEqual(self.run_bench(*args, "--session3-controls", "--out", str(path.parent / "matched-good")),
                         0, self.stderr.getvalue())

    def test_dense_t1_pair_uses_no_drafter_on_both_sides(self):
        path = self.paths["binary"]
        code = path.read_text().replace(
            "print('strata mtp: draft head over 4 tokens (1.1 MiB)', file=sys.stderr)",
            "assert '--mtp' not in sys.argv and '--suffix-draft' in sys.argv")
        code += """
print('accepted per round 0:2 1:0 2:0 3:0 4:0')
if os.environ['STRATA_FUSE_DENSE_T1'] == '1':
    print('strata dense T1: fused 2048x(8192+4096) gfx1101', file=sys.stderr)
"""
        path.write_text(code)
        self.assertEqual(self.run_bench("--arm", "dense-t1-pair"), 0, self.stderr.getvalue())
        report = json.loads((self.paths["out"] / "report.json").read_text())
        self.assertTrue(all("--mtp" not in cmd and cmd[cmd.index("--mtp-max-t") + 1] == "1"
                            for cmd in report["commands"].values()))
        self.assertTrue(all(r["measured_candidate_dispatch"] == (r["side"] == "B") for r in report["runs"]))

    def test_ordered_mtp_has_no_lookup_and_needs_neural_proposals(self):
        totals = dict(rounds=5, width=3, drafts=5, accepted=3)
        text = "accepted per round 0:3 1:1 2:1"
        ev = bench.mode_evidence(text, totals, 8, False, False, suffix_disabled=True)
        self.assertEqual(ev["draft_sources"]["mtp"], {"offered": 5, "accepted": 3})
        for bypass in ("suffix drafts 0 windows, drafts accepted 0 of 0", "lookup chain 1 windows"):
            with self.assertRaisesRegex(ValueError, "must not use suffix/lookup"):
                bench.mode_evidence(text + "\n" + bypass, totals, 8, False, False, suffix_disabled=True)

    def test_qsa_prefix_needs_matching_uncounted_dispatch_and_stride(self):
        # Controlled child process: a switch is not evidence the kernel was selected.
        path = self.paths["binary"]
        marker = "qsa topk: gfx1101 prefix register<11> selected stride=10242"
        original = path.read_text()
        args = ("--arm", "qsa-prefix", "--max-context", "40960")
        with patch.object(bench, "swap_used_kib", return_value=0):
            for name, condition, line in (
                ("silent", "False", marker),
                ("both", "True", marker),
                ("wrong", "os.environ['STRATA_QSA_PREFIX']=='1'", marker.replace("10242", "8194")),
                ("good", "os.environ['STRATA_QSA_PREFIX']=='1'", marker),
            ):
                path.write_text(original + f"\nif {condition}: print({line!r}, file=sys.stderr)\n")
                out = path.parent / name
                self.assertEqual(self.run_bench(*args, "--out", str(out)), int(name != "good"))
        report = json.loads((path.parent / "good" / "report.json").read_text())
        self.assertEqual(report["env"]["A"]["STRATA_QSA_PREFIX"], "0")
        self.assertEqual(report["env"]["B"]["STRATA_QSA_PREFIX"], "1")
        for n in (16384, 45052):
            self.assertEqual(self.run_bench("--arm", "qsa-prefix", "--dry-run", "--max-context", str(n)), 1)

    def test_qsa_variants_isolated_from_prefix_and_require_both_dispatches(self):
        path = self.paths["binary"]
        original = path.read_text()
        for arm, switch, marker in (("shelf-qsa-wave", "STRATA_SHELF_QSA_WAVE", "shelf-wave"),
                                    ("qsa-compact", "STRATA_QSA_COMPACT", "compact"),
                                    ("qsa-wave-rank", "STRATA_QSA_WAVE_RANK", "wave-rank")):
            baseline = "compact" if arm == "qsa-wave-rank" else "prefix"
            args = ("--arm", arm, "--max-context", "40960")
            with patch.object(bench, "swap_used_kib", return_value=0):
                for mode in ("silent", "both-prefix", "good"):
                    path.write_text(original + f"""
assert os.environ['STRATA_QSA_PREFIX'] == '1'
enabled = os.environ[{switch!r}] == '1'
kind = {marker!r} if enabled and {mode!r} != 'both-prefix' else {baseline!r}
if enabled or {mode!r} != 'silent':
    print("qsa topk: gfx1101", kind, "register<11> selected stride=10242", file=sys.stderr)
""")
                    out = path.parent / (arm + mode)
                    self.assertEqual(self.run_bench(*args, "--out", str(out)), int(mode != "good"))
            a, b = bench.arm_env(arm)
            self.assertEqual(a | {switch: "1"}, b)
            self.assertEqual(a[switch], "0")

    def test_late_swift_quality_cli_is_separate_and_blocks_timed_output_drift(self):
        argv, _ = self.setup_inplace(95324)
        path = self.paths["binary"]
        code = '''#!/usr/bin/env python3
import os, struct, sys
count = int(sys.argv[sys.argv.index("--max-new")+1])
mode = "timed"
range_spec = os.getenv("STRATA_LOGITS_DUMP_RANGE")
out = os.getenv("STRATA_LOGITS_DUMP")
if out is not None:
    mode = "late" if range_spec is not None else "prefix"
    start, end = map(int, range_spec.split(':')) if range_spec else (2, count+2)
    row = struct.pack('<f', 5.0) + b'\\0' * (248320 * 4 - 4)
    with open(out, 'wb') as f:
        if range_spec:
            f.write(struct.pack('<4sIqq', b'SLOG', 1, start, end))
        for seq in range(count):
            p = seq + 2
            f.write(struct.pack('<4iq', 0x53474F4C, 1, 248320, seq, p))
            if start <= p < end:
                f.write(row)
print("diagnostic mode: " + mode)
print("strata generate: GPU 0: AMD Radeon RX 7800 XT (gfx1101)", file=sys.stderr)
print("strata generate: experts from the GGUF shards in place, no experts.bin", file=sys.stderr)
print("strata mtp: draft head over 95324 tokens (1.1 MiB)", file=sys.stderr)
print("strata mtp: draft layer loaded (native Q4_K/Q4_K), 200 MiB", file=sys.stderr)
print("prompt  : 1 2 3")
ids = [0] * count
MODE_CHANGE
print("output  : " + ' '.join(map(str, ids)))
print(f"speculation  {count} rounds of 5, drafts accepted 0 of 0 (0.000), 1.00 tokens per round")
print(f"accepted per round 0:{count} 1:0 2:0 3:0 4:0")
print("resident RAM   1.00 GiB of experts in RAM, 0 blob reads from the file")
print("expert tiers   decode: RAM 2 blobs, files 0 blobs, 0.0 MB read from the files")
print("prefill expert file bytes: 0")
print(f"decode  {count} tokens in 20.0 ms  ->  {count*50:.2f} tok/s")
print("prefill  2 tokens in 0.5 ms  ->  4000.00 tok/s  (time to first token 4.4 ms)")
'''
        # Both timed arms independently agree with one another, so only the
        # comparison to the late diagnostic run catches the drift.
        for bad in (False, True):
            suffix = "bad" if bad else "good"
            out = path.parent / suffix
            path.write_text(code.replace("MODE_CHANGE", 'if mode == "timed": ids[-1] = 1' if bad else ""))
            with patch.object(bench, "swap_used_kib", return_value=0), patch.dict(
                    os.environ, {"STRATA_LOGITS_DUMP_RANGE": "ambient must not leak"}):
                self.assertEqual(self.run_bench(*argv, "--out", str(out), "--max-new", "16",
                                 "--late-quality-start", "8", "--scratch-dir", str(path.parent)),
                                 int(bad), self.stderr.getvalue())
            report = json.loads((out / "report.json").read_text())
            self.assertFalse(report["late_quality"]["timed"])
            self.assertEqual(report["late_quality"]["kld"], [0.0] * 8)
            self.assertEqual(report["late_quality"]["rows_start_pos"], 10)
            self.assertIn("diagnostic mode: prefix", (out / "quality-A.log").read_text())
            self.assertIn("diagnostic mode: late", (out / "late-quality-B.log").read_text())
            self.assertIn("diagnostic mode: timed", (out / "1-A.log").read_text())
            if bad:
                self.assertIn("timed run differed from late quality replay", self.stderr.getvalue())
                self.assertEqual(report["status"], "incomplete")
            else:
                self.assertEqual(len(report["runs"]), 6)
                self.assertEqual(report["status"], "measured; not a promotion gate")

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
        fixed = "print('speculation  2 rounds of 5, drafts accepted 0 of 0 (0.000), 1.00 tokens per round')\n"
        self.assertIn(fixed, original)
        dump_block = """if 'STRATA_LOGITS_DUMP' in os.environ:
    with open(os.environ['STRATA_LOGITS_DUMP'], 'wb') as dump:
        for seq in range(2):
            dump.write(struct.pack('<4iq', 0x53474F4C, 1, 4, seq, 2 + seq))
            dump.write(struct.pack('<4f', 2, 0, 1, 0))
"""
        spec_dump = """if 'STRATA_LOGITS_DUMP' in os.environ:
    with open(os.environ['STRATA_LOGITS_DUMP'], 'wb') as dump:
        dump.write(struct.pack('<4iq', 0x53474F4C, 1, 4, 0, 2))
        dump.write(struct.pack('<4f', 2, 0, 1, 0))
        dump.write(struct.pack('<4iq', 0x53474F4C, 2, 4, 1, 3))
        dump.write(struct.pack('<8f', 2, 0, 1, 0, 2, 0, 1, 0))
"""
        self.assertIn(dump_block, original)
        path.write_text(original.replace(fixed, "").replace(dump_block, spec_dump) +
                        '\nimport sys\nwidth = sys.argv[sys.argv.index("--spec") + 1]\n'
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
                    text.replace("4.4 ms", "0.1 ms"),
                    text.replace("60.42 tok/s", "300.42 tok/s"),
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
        self.assertFalse(report["gates"]["zero_ssd"]["pass"])
        self.assertEqual(report["gates"]["zero_ssd"]["max_swap_used_kib"], 512)
        meminfo = self.paths["tokens"]
        meminfo.write_text("SwapTotal: 128 kB\nSwapFree: 129 kB\n")
        with self.assertRaises(ValueError):
            bench.swap_used_kib(meminfo)

    def test_scoped_prefill_bytes_exclude_startup_and_no_pass_on_older_engine(self):
        path = self.paths["binary"]
        original = path.read_text()
        marker = "prefill expert file bytes: 0"
        path.write_text(original.replace(marker, "prefill expert file bytes: 1"))
        self.assertEqual(self.run_bench("--out", str(path.parent / "spill")), 1)
        path.write_text(original.replace(marker, ""))
        self.assertEqual(self.run_bench(), 0)
        report = json.loads((self.paths["out"] / "report.json").read_text())
        self.assertFalse(report["gates"]["zero_ssd"]["pass"])
        self.assertFalse(report["gates"]["zero_ssd"]["prefill_measured"])
        self.assertIsNone(report["runs"][0]["expert_prefill_file_bytes"])

    def test_timed_trace_only_and_first_token_is_not_double_counted(self):
        path = self.paths["binary"]
        base = path.read_text().replace("print('speculation", "if 'STRATA_SPEC_TRACE' not in os.environ: print('speculation")
        path.write_text(base + """
if 'STRATA_SPEC_TRACE' in os.environ:
    assert 'STRATA_LOGITS_DUMP' not in os.environ
    with open(os.environ['STRATA_SPEC_TRACE'], 'w') as f:
        print("5 4 1 12.000 0.10 0.20 1.00 1.00", file=f)
    print('speculation  2 rounds of 5, drafts accepted 4 of 4 (1.000), 3.00 tokens per round')
""")
        self.assertEqual(self.run_bench("--decode-bin-tokens", "1024"), 0, self.stderr.getvalue())
        report = json.loads((self.paths["out"] / "report.json").read_text())
        self.assertEqual(report["summary"]["B"]["ttft_ms"]["median"], 4.4)
        self.assertEqual(report["summary"]["A"]["prefill_ms"]["median"], 0.5)
        self.assertEqual(report["summary"]["A"]["decode_ms"]["median"], 33.1)
        self.assertEqual(len(list(self.paths["out"].glob("*.trace"))), 6)
        self.assertNotIn("last_bin_tok_s", report["summary"]["A"])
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

    def test_decimal_trace_clock_keeps_exact_grammar_and_integer_ticks(self):
        for text, us in (("1", 1000), ("000.001", 1), ("1.2", 1200),
                         ("22.21", 22210), ("1000.999", 1000999)):
            with self.subTest(text=text):
                self.assertEqual(bench.trace_round_us(text), us)
        for bad in ("", "-0.001", "1e1", "1.", "１.２", "1.1.1",
                    "+1.000", "1_2.000", "00.0001", "0.000"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench.trace_round_us(bad)

    def test_equal_printed_trace_totals_cannot_create_a_spurious_slowdown(self):
        path = self.paths["tokens"]
        text = "speculation  3 rounds of 3, drafts accepted 0 of 0 (0.000)"

        def two_rounds(first, second):
            path.write_text(f"1 0 0 {first} 0 0\n1 0 0 {second} 0 0\n")
            return bench.decode_bins(path, text, 3, 1024, 31.0)[0]

        a, b = two_rounds("10.100", "20.200"), two_rounds("10.000", "20.300")
        self.assertEqual(a["round_ms"], 30.3)
        self.assertEqual(b["tok_s"] / a["tok_s"], 1.0)
        # A real one-microsecond difference still counts.
        self.assertLess(two_rounds("10.001", "20.300")["tok_s"], a["tok_s"])
        for invalid in ("1e-1", "0.0001", "0.000", "inf", "-1.000", "9" * 400 + ".000"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                two_rounds(invalid, "20.300")
        # Only the second round is in this trace. Its 0.5 us rounding
        # allowance plus stdout's 50 us cannot explain an extra 51 us.
        path.write_text("1 0 0 1.051 0 0\n")
        with self.assertRaisesRegex(ValueError, "trace exceeds"):
            bench.decode_bins(path, text.replace("3 rounds", "2 rounds"), 2, 1024, 1.0)

    def test_verify_is_streamed_but_still_checks_the_truncated_last_window(self):
        path = self.paths["tokens"]
        path.write_bytes(struct.pack("<4iq2f", 0x53474F4C, 1, 2, 0, 2, 3, 4)
                         + struct.pack("<4iq2f", 0x53474F4C, 2, 2, 1, 3, 5, 6))
        rows = bench.committed(path, 2, 2, 2, dict(rounds=2, width=5, accepted=0, drafts=1))
        self.assertEqual(list(next(rows)), [3, 4])
        with self.assertRaises((ValueError, EOFError)):
            list(rows)

    def test_log_copy_warning_or_missing_terminal_record_is_fatal(self):
        binary = self.paths["binary"]
        source = binary.read_text()
        for i, failure in enumerate(("copy failed: unknown error", "write failed")):
            binary.write_text(source + f"print('strata verify: STRATA_LOGITS_DUMP {failure}', file=sys.stderr)\n")
            self.assertEqual(self.run_bench("--out", str(binary.parent / f"warning{i}")), 1)
        # Second window verified three rows but accepted zero drafts. The third
        # window should start at position four. Without it the bytes still
        # appear sufficient to fill all four logits rows.
        source = (source.replace("0x53474F4C, 1", "0x53474F4C, 1+2*seq")
                  .replace("2, 0, 1, 0))", "0, 2, 1, 0)*(1+2*seq))")
                  .replace("output  : 3 1", "output  : 1 1 1 1")
                  .replace("2 tokens in 33.1", "4 tokens in 66.2")
                  .replace("2 rounds of 5, drafts accepted 0 of 0 (0.000), 1.00",
                           "3 rounds of 5, drafts accepted 1 of 3 (0.333), 1.33"))
        binary.write_text(source)
        self.assertEqual(self.run_bench("--max-new", "4"), 1)
        report = json.loads((self.paths["out"] / "report.json").read_text())
        self.assertFalse(report["gates"]["kld"]["pass"])
        binary.write_text(source.replace("print('prompt", """        dump.write(struct.pack('<4iq8f', 0x53474F4C, 2, 4, 2, 4, *([0, 2, 1, 0]*2)))
print('prompt"""))
        self.assertEqual(self.run_bench("--max-new", "4", "--out", str(binary.parent / "full")), 0,
                         self.stderr.getvalue())

    def test_width_is_bound_to_totals_and_invalid_trace_probabilities_are_not_timing(self):
        path = self.paths["tokens"]
        text = "speculation  2 rounds of 3, drafts accepted 2 of 2 (1.000)"
        for bad in ("3 2 0 12.0 -0.1 0", "3 2 0 12.0 0 1.2", "3 2 0 12.0 1 1 1 1"):
            path.write_text(bad)
            with self.assertRaises(ValueError):
                bench.decode_bins(path, text, 4, 8, 14.1)
        path.write_text("5 4 1 12.0 0 0\n")
        with self.assertRaises(ValueError):
            bench.decode_bins(path, text.replace("2 of 2", "4 of 4"), 6, 8, 14.1)

    def test_semantic_profile_identity_and_invalid_rankings(self):
        profile = self.paths["profile"]
        candidate = profile.with_name("duplicate.bin")
        for raw in (profile.read_bytes() + struct.pack("<10240i", 0, *([-1] * 10239)), b"not a profile"):
            candidate.write_bytes(raw)
            self.assertEqual(self.run_bench("--dry-run", "--arm", "profile", "--candidate-profile", str(candidate)), 1)

    def test_early_ple_needs_proof_of_distinct_active_graph_paths(self):
        binary = self.paths["binary"]
        self.assertEqual(self.run_bench("--arm", "early-ple"), 1)
        binary.write_text(binary.read_text() + """
assert os.environ["STRATA_AB_TRACE_EARLY_PLE"] == "1"
print("strata verify: Swift early PLE graph mode=" + os.environ["STRATA_VERIFY_EARLY_PLE_FLAG"], file=sys.stderr)
""")
        self.assertEqual(self.run_bench("--arm", "early-ple", "--out", str(binary.parent / "proof")), 0)

    def test_router_requires_actual_consistent_swaps_on_timed_launches(self):
        binary = self.paths["binary"]
        source = binary.read_text() + """
if 'STRATA_SWIFT_RESIDENT_MARGIN' in os.environ:
    print('strata verify: experimental Swift resident routing ranks 7..8, margin=0.125 T=1, changes output', file=sys.stderr)
    print('route-resident: margin=0.125 ranks=7-8 windows T<=8 (decode): tail_nonres=10 swaps=1 (10.0%) nonres_entries before=11 after=10', file=sys.stderr)
"""
        for i, bad in enumerate((source.replace("swaps=1", "swaps=0").replace("after=10", "after=11"),
                                 source.replace("after=10", "after=9"), source.split("    print('route-resident:")[0])):
            binary.write_text(bad)
            self.assertEqual(self.run_bench("--arm", "resident-router", "--out", str(binary.parent / str(i))), 1)
        binary.write_text(source)
        self.assertEqual(self.run_bench("--arm", "resident-router"), 0, self.stderr.getvalue())

    def test_same_size_source_or_pack_replacement_requires_new_provenance(self):
        pack = self.paths["pack"]
        for file in (self.paths["native"], pack / "dense.bin", pack / "index.txt", pack / "experts.bin"):
            original = file.read_bytes()
            new = original.replace(b"ssm_in", b"ssm_oz") if file == self.paths["native"] else b"z" + original[1:]
            if file.name == "index.txt":
                new = original.replace(b"1024", b"1025")
            self.assertNotEqual(new, original)
            file.write_bytes(new)
            self.assertEqual(self.run_bench("--dry-run"), 1, file.name)
            file.write_bytes(original)
        sidecar = pack / "experts.bin.src.json"
        sidecar.write_text(json.dumps(dict(json.loads(sidecar.read_text()), schema=1)))
        self.assertEqual(self.run_bench("--dry-run"), 1)

    def test_ple_row_width_and_payload_must_match_native_q4_lite(self):
        ple = self.paths["ple"]
        good = ple.read_bytes()
        for value in (good[:-1], good + b"x", good.replace(struct.pack("<Q", 128), struct.pack("<Q", 160))):
            ple.write_bytes(value)
            self.assertEqual(self.run_bench("--dry-run"), 1)

    def test_system_faults_are_diagnostic_not_attributed_to_expert_reads(self):
        proc = self.paths["out"].with_name("vmstat")
        proc.write_text("pswpin 10\npswpout 20\npgmajfault 123\n")
        self.assertEqual(bench.swap(proc), (10, 20, 123))
        before, after = (10, 20, 123), (10, 20, 125)
        with patch.object(bench, "swap", side_effect=[before] + [after] * 15), \
                patch.object(bench, "swap_used_kib", return_value=0):
            self.assertEqual(bench.main(self.args), 0)
        report = json.loads((self.paths["out"] / "report.json").read_text())
        self.assertTrue(report["gates"]["zero_ssd"]["pass"])
        self.assertEqual(report["quality_runs"][0]["pgmajfault_delta"], 2)
        self.assertEqual(report["quality_runs"][0]["expert_file_reads"], 0)

    def test_hash_once_then_verify_identity_on_every_launch(self):
        with patch.object(bench, "sha", wraps=bench.sha) as hashed:
            self.assertEqual(self.run_bench(), 0, self.stderr.getvalue())
        paths = [call.args[0] for call in hashed.call_args_list]
        for f in (self.paths["native"], self.paths["pack"] / "experts.bin", self.paths["pack"] / "dense.bin"):
            self.assertEqual(paths.count(f), 1)
        # An atomic replacement can preserve the length and last write time.
        binary = self.paths["binary"]
        binary.write_text(binary.read_text() + """
from pathlib import Path
import shutil
src = Path(sys.argv[sys.argv.index('--pack') + 1]) / "experts.bin"
new = src.with_suffix(".new")
shutil.copy2(src, new)
new.replace(src)
""")
        self.assertEqual(self.run_bench("--out", str(binary.parent / "changed")), 1)
        self.assertIn("input changed", self.stderr.getvalue())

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

    def test_paged_prefill_requires_real_resolve_with_matched_dma(self):
        a, b = bench.arm_env("kv-paged-prefill")
        self.assertEqual(a["STRATA_KV_HOST_DMA"], "1")
        self.assertEqual(b["STRATA_KV_HOST_DMA"], "1")
        self.assertEqual(a["STRATA_PF_KV_PAGED"], "0")
        self.assertEqual(b["STRATA_PF_KV_PAGED"], "1")
        self.paths["tokens"].write_text("2 " * 16400)
        cmd = ("--dry-run", "--arm", "kv-paged-prefill", "--kv-resident", "8192")
        self.assertNotEqual(self.run_bench(*cmd), 0)
        self.assertNotEqual(self.run_bench(*cmd, "--expert-cache-slots", "4001"), 0)
        self.assertEqual(self.run_bench(*cmd, "--expert-cache-slots", "4000"), 0)
        planned = json.loads(self.stdout.getvalue())
        self.assertTrue(all(c[c.index("--expert-cache") + 1] == "4000" and "--no-prefill-borrow" in c
                            for c in planned["commands"].values()))
        self.assertEqual(bench.prefill_chunk_shape(
            "strata prefill: KV comparison chunks=8192,8192,15\n", 16400), [8192, 8192, 15])
        for line in ("", "strata prefill: KV comparison chunks=8192,8192,0\n",
                     "strata prefill: KV comparison chunks=8192,8192,14\n"):
            with self.assertRaises(ValueError):
                bench.prefill_chunk_shape(line, 16400)
        stream = "strata generate: KV streaming: 8192 of 32768 cells per QSA layer in VRAM\n"
        marker = ("strata prefill: paged KV (no full-prefix staging), "
                  "resident-map cumulative misses=512 lookups=2048 calls=8\n")

        def evidence(log, side):
            return bench.kv_evidence(log, "kv-paged-prefill", side, 8192, 32768, 16400)

        self.assertEqual(evidence(stream, "A")["paged_prefill"], None)
        self.assertEqual(evidence(stream + marker, "B")["paged_prefill"],
                         dict(misses=512, lookups=2048, calls=8))
        for invalid, side in ((stream, "B"), (stream + marker, "A"),
                              (stream + marker.replace("calls=8", "calls=0"), "B"),
                              (stream + marker.replace("misses=512", "misses=2148"), "B"),
                              (stream + marker + marker, "B"),
                              (stream + marker.replace("calls=8", "calls=bad") + marker, "B")):
            with self.subTest(log=invalid, side=side), self.assertRaises(ValueError):
                evidence(invalid, side)

    def test_page_candidate_prefill_requires_both_exact_routes(self):
        a, b = bench.arm_env("kv-page-candidates")
        for env in (a, b):
            self.assertEqual(env["STRATA_PF_KV_PAGED"], "1")
            self.assertEqual(env["STRATA_KV_HOST_DMA"], "1")
        self.assertEqual(a["STRATA_PF_KV_PAGE_CANDIDATES"], "0")
        self.assertEqual(b["STRATA_PF_KV_PAGE_CANDIDATES"], "1")
        stream = "strata generate: KV streaming: 8192 of 32768 cells per QSA layer in VRAM\n"
        paged = ("strata prefill: paged KV (no full-prefix staging), "
                 "resident-map cumulative misses=512 lookups=2048 calls=8\n")
        page = "strata prefill: exact QSA page candidates (paged resolve)\n"
        grouping = "strata prefill: exact QSA page candidates expanded causal group 3->32\n"

        def evidence(log, side):
            return bench.kv_evidence(log, "kv-page-candidates", side, 8192, 32768, 16400)

        self.assertIsNone(evidence(stream + paged, "A")["page_candidates"])
        self.assertEqual(evidence(stream + page + grouping + paged, "B")["page_candidates"], (3, 32))
        for log, side in ((stream, "A"), (stream + page + paged, "B"),
                          (stream + page + grouping + paged, "A"), (stream + grouping + paged, "B"),
                          (stream + page + grouping.replace("3->32", "3->3") + paged, "B")):
            with self.subTest(side=side, log=log), self.assertRaises(ValueError):
                evidence(log, side)

    def test_compact_prompt_scorer_requires_real_tiled_execution(self):
        log = ("strata prefill: compact QSA score slab cells=16777344 reference=67109376 "
               "tiles=96 peak_pitch=262146\n")
        self.assertEqual(bench.qsa_score_slab_evidence(log, "B", 1048576),
                         dict(cells=16777344, reference=67109376, tiles=96, peak_pitch=262146))
        self.assertIsNone(bench.qsa_score_slab_evidence("", "A", 1048576))
        for bad, side in (("", "B"), (log, "A"), (log + log, "B"), (log.replace("tiles=96", "tiles=0"), "B"),
                          (log.replace("262146", "262147"), "B"), (log.replace("16777344", "16777345"), "B")):
            with self.subTest(side=side, log=bad), self.assertRaises(ValueError):
                bench.qsa_score_slab_evidence(bad, side, 1048576)
        a, b = bench.arm_env("qsa-score-slab")
        self.assertEqual(a["STRATA_PF_QSA_SCORE_COMPACT"], "0")
        self.assertEqual(b["STRATA_PF_QSA_SCORE_COMPACT"], "1")
        self.assertNotIn("STRATA_SELECT_SIMT", b)

    def test_recorded_gdn_factors_demand_real_commits(self):
        log = "strata GDN: recorded-factor multi-row decode commits=8\n"
        self.assertEqual(bench.gdn_factor_evidence(log, "B", timed=True, rounds=40), 8)
        self.assertEqual(bench.gdn_factor_evidence("", "A", timed=True, rounds=40), 0)
        self.assertEqual(bench.gdn_factor_evidence(log.replace("=8", "=0"), "B", timed=False, rounds=2), 0)
        for text, side in ((log, "A"), ("", "B"), (log+log, "B"),
                           (log.replace("=8", "=0"), "B"), (log.replace("=8", "=41"), "B")):
            with self.subTest(log=text, side=side), self.assertRaises(ValueError):
                bench.gdn_factor_evidence(text, side, timed=True, rounds=40)

    def test_architecture_path_must_do_work(self):
        log = "  ple io: 65536 rows, 3.0% row-cache hits, 62421 SSD reads, compact plans=3\n"
        self.assertEqual(bench.ple_compact_evidence(log, "B"), 3)
        absent = log.replace(", compact plans=3", "")
        self.assertEqual(bench.ple_compact_evidence(absent, "A"), 0)
        for text, side in ((absent, "B"), (log, "A"), (log + log, "B"),
                           (log.replace("plans=3", "plans=0"), "B")):
            with self.assertRaises(ValueError):
                bench.ple_compact_evidence(text, side)
        log = "strata MTP lookup: 19 neural rounds bypassed (generate)\n"
        self.assertEqual(bench.mtp_handoff_evidence(log, "B", True), 19)
        no_hit = log.replace("19", "0")
        self.assertEqual(bench.mtp_handoff_evidence(no_hit, "B", False), 0)
        self.assertEqual(bench.mtp_handoff_evidence("", "A", True), 0)
        for text, side in ((log, "A"), ("", "B"), (no_hit, "B"), (log + log, "B")):
            with self.assertRaises(ValueError):
                bench.mtp_handoff_evidence(text, side, True)

    def test_dense_ple_requires_actual_elided_io(self):
        log = "  ple io: 131072 rows, 0.0% row-cache hits, 118205 SSD reads, dense elided=8224 extra=63340544 B leased=32\n"
        fallback = log.split(", dense elided=")[0] + "\n"
        self.assertEqual(bench.ple_dense_evidence(log, "B"),
                         {"elided": 8224, "extra_bytes": 63340544, "extra_cells_peak": 32})
        self.assertEqual(bench.ple_dense_evidence(fallback, "A"),
                         {"elided": 0, "extra_bytes": 0, "extra_cells_peak": 0})
        for text, side in ((log, "A"), (fallback, "B"), (log + log, "B"),
                           (log.replace("elided=8224", "elided=0"), "B"),
                           (log.replace("leased=32", "leased=129"), "B")):
            with self.assertRaises(ValueError):
                bench.ple_dense_evidence(text, side)
        a, b = bench.arm_env("ple-dense-read")
        self.assertEqual(a["STRATA_PLE_DENSE_READ"], "0")
        self.assertEqual(b["STRATA_PLE_DENSE_READ"], "1")
        for key in ("STRATA_PLE_COMPACT_PLAN", "STRATA_PLE_LAZY_COMPACT", "STRATA_PLE_PAIR_PAGES"):
            self.assertEqual(a[key], "1")
            self.assertEqual(b[key], a[key])

    def test_ple_window_dedup_needs_real_savings_and_matched_row_counts(self):
        arm = "ple-window-dedup"
        args, _ = self.setup_inplace(95324)
        opts = (*args, "--arm", arm, "--expert-cache-slots", "40", "--decode-wall-receipt",
                "--max-new", "8", "--dry-run")
        self.assertEqual(self.run_bench(*opts), 0, self.stderr.getvalue())
        plan = json.loads(self.stdout.getvalue())
        a, b = plan["env"]["A"], plan["env"]["B"]
        self.assertEqual(b, a | {"STRATA_R21_PLE_WINDOW_DEDUP": "1"})
        self.assertEqual(a["STRATA_R21_PLE_WINDOW_DEDUP"], "0")
        self.assertEqual(a["STRATA_PLE_BATCH_PREFETCH"], "1")
        for cmd in plan["commands"].values():
            self.assertIn("--stats", cmd)
            for flag, value in (("--mtp-max-t", "3"), ("--suffix-draft", "0"), ("--pipeline-windows", "0")):
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
        base = "  ple io: 160 rows, 90.0% row-cache hits, 8 SSD reads"
        treat = base.replace("160", "152") + ", R21 saved=8 rows"
        for text, side in ((base, "B"), (treat, "A"), (treat + "\n" + treat, "B"),
                           (treat.replace("=8", "=0"), "B"), (treat.replace("=8", "=8.0"), "B"),
                           (treat + ", R21 saved=8 rows", "B"), (treat.replace("152", "0"), "B")):
            with self.assertRaises(ValueError):
                bench.ple_window_evidence(text, side)
        common = dict(speculation={"width": 3}, accepted_per_round=[1, 2], draft_sources=[1, 2])
        a = dict(common, ple_window=bench.ple_window_evidence(base, "A") | {"gpu": "same"})
        b = dict(common, ple_window=bench.ple_window_evidence(treat, "B") | {"gpu": "same"})
        bench.candidate_pair(arm, a, b)
        for bad in ({"gpu": "other"}, {"saved": 9}, {"requests": 160}):
            with self.assertRaises(ValueError):
                bench.candidate_pair(arm, a, dict(b, ple_window=b["ple_window"] | bad))

    def test_flight_join_requires_actual_inflight_work(self):
        log = "  ple io: 160 rows, 0.0% row-cache hits, 52 SSD reads, in-flight joined rows=8\n"
        absent = log.replace(", in-flight joined rows=8", "")
        self.assertEqual(bench.ple_flight_join_evidence(log, "B", timed=True), 8)
        self.assertEqual(bench.ple_flight_join_evidence(absent, "A", timed=True), 0)
        self.assertEqual(bench.ple_flight_join_evidence(absent, "B", timed=False), 0)
        for text, side in ((log, "A"), (absent, "B"), (log + log, "B"),
                           (log.replace("rows=8", "rows=0"), "B"),
                           (log.replace("rows=8", "rows=161"), "B")):
            with self.assertRaises(ValueError):
                bench.ple_flight_join_evidence(text, side, timed=True)
        a, b = bench.arm_env("ple-flight-join")
        self.assertEqual(a["STRATA_PLE_JOIN_INFLIGHT"], "0")
        self.assertEqual(b["STRATA_PLE_JOIN_INFLIGHT"], "1")
        for key in ("STRATA_PLE_BATCH_PREFETCH", "STRATA_PLE_PARTIAL_PREFETCH", "STRATA_PLE_RETIRED_PAGES"):
            self.assertEqual(a[key], "1")
            self.assertEqual(b[key], a[key])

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
        with patch.object(bench, "swap", side_effect=[(1, 1, 0), (1, 2, 0)]):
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

    def ple_stub(self):
        p = self.paths
        p["tokens"].write_text("2 " * 4097)
        stub = (p["binary"].read_text().replace("2 + seq", "4096 + seq")
                .replace("prompt  : 1 2 3", "prompt  : ' + '2 ' * 4097 + '")
                .replace("2 tokens in 0.5 ms  ->  4221.60", "4096 tokens in 1000 ms  ->  4096")
                .replace("token 4.4 ms", "token 1004 ms"))
        stub += """
mode = int(os.environ["STRATA_PLE_Q8_TRANSFER"])
assert all(os.environ["STRATA_" + k] == "1" for k in ("PLE_TRANSFER_PROBE", "PLE_COPY_STREAM_GENERIC", "PLE_BATCH"))
print(f"strata PLE transfer: offset=0 tokens=4096 direct_q8=1 batch=1 side=1 packed={mode} bytes={4096*(2176 if mode else 8192)} early=0 host_wait_us=371", file=sys.stderr)
"""
        return stub

    def test_ple_q8_groups_requires_smaller_transfer_and_fused_indexed_rows(self):
        opts = ["--arm", "ple-q8-groups"]
        self.assertIn(opts[-1], bench.ARMS)
        p = self.paths
        stub = self.ple_stub().replace('print(f"strata PLE transfer:', '''idx = int(os.environ["STRATA_PLE_Q8_GROUPS"])
assert mode == 1 and os.environ["STRATA_PLE_Q8_IMAGE"] == "1"
print(f"strata PLE transfer:''').replace("4096*(2176 if mode else 8192)", "1146880 if idx else 8912896") + """
print("strata PLE image: offset=0 tokens=4096 native=1 f16=0 low=0 expanded=0 fused=3", file=sys.stderr)
if idx:
    print("strata PLE groups: offset=0 tokens=4096 distinct=1024 indexed=3", file=sys.stderr)
"""
        p["binary"].write_text(stub)
        self.assertEqual(self.run_bench(*opts), 0, self.stderr.getvalue())
        report = json.loads((p["out"] / "report.json").read_text())
        for r in report["runs"] + report["quality_runs"]:
            event = r["ple_transfer"][0]
            self.assertEqual((event["bytes"], event["distinct"]), (8912896, 0) if r["side"] == "A" else (1146880, 1024))
        for i, (old, new) in enumerate((("indexed=3", "indexed=2"), ("distinct=1024", "distinct=1025"),
                                        ("1146880", "1114112"), ("if idx:", "if True:"),
                                        ("if idx:", "if False:"), ("idx = int(", "idx = 0 if 'STRATA_LOGITS_DUMP' not in os.environ else int("),
                                        ("2, 0, 1, 0", "2, -0.0 if os.environ['STRATA_PLE_Q8_GROUPS']=='1' else 0, 1, 0"))):
            p["binary"].write_text(stub.replace(old, new))
            self.assertNotEqual(self.run_bench(*opts, "--out", str(p["out"].parent / f"bad-groups-{i}")), 0)

    def test_ple_groups_accepts_only_proven_indexed_chunks_alongside_dense_and_fp32(self):
        events = (
            "strata PLE transfer: offset=0 tokens=4096 direct_q8=1 batch=1 side=1 packed=1 bytes=7831552 early=1 host_wait_us=0\n"
            "strata PLE image: offset=0 tokens=4096 native=0 f16=0 low=1 expanded=0 fused=4\n"
            "strata PLE groups: offset=0 tokens=4096 distinct=7168 indexed=4\n"
            "strata PLE transfer: offset=4096 tokens=4096 direct_q8=1 batch=1 side=1 packed=1 bytes=8912896 early=0 host_wait_us=4\n"
            "strata PLE image: offset=4096 tokens=4096 native=0 f16=0 low=1 expanded=0 fused=4\n"
            "strata PLE transfer: offset=8192 tokens=1 direct_q8=1 batch=1 side=1 packed=0 bytes=8192 early=1 host_wait_us=0\n")
        chunks = bench.ple_transfer(events, "B", 8193, groups=True)
        self.assertEqual([c["distinct"] for c in chunks], [7168, 0, 0])
        for bad in (events.replace("distinct=7168", "distinct=7169").replace("7831552", "7832640"),
                    events + events.splitlines()[2], events.replace("groups: offset=0", "groups: offset=4096"),
                    events.replace("expanded=0 fused=4", "expanded=1 fused=3")):
            with self.assertRaises(ValueError):
                bench.ple_transfer(bad, "B", 8193, groups=True)

    def test_ple_q8_image_requires_packed_control_and_dispatch(self):
        opts = ["--arm", "ple-q8-image"]
        self.assertIn(opts[-1], bench.ARMS)
        self.assertNotEqual(self.run_bench(*opts, "--dry-run"), 0)
        p = self.paths
        stub = self.ple_stub() + """
assert mode == 1
fused = int(os.environ["STRATA_PLE_Q8_IMAGE"])
print(f"strata PLE image: offset=0 tokens=4096 native=1 f16=0 low=0 expanded={3*(1-fused)} fused={3*fused}", file=sys.stderr)
"""
        p["binary"].write_text(stub)
        self.assertEqual(self.run_bench(*opts), 0, self.stderr.getvalue())
        report = json.loads((p["out"] / "report.json").read_text())
        for r in report["runs"] + report["quality_runs"]:
            event = r["ple_transfer"][0]
            self.assertEqual(event["bytes"], 4096 * 2176)
            self.assertEqual((event["expanded"], event["fused"]), (3, 0) if r["side"] == "A" else (0, 3))
        for i, (old, new) in enumerate((("fused = int(", "fused = 0 if 'STRATA_LOGITS_DUMP' not in os.environ else int("),
                                        ("native=1", "native={1-fused}"), ("3*fused", "4*fused"),
                                        ("2, 0, 1, 0", "2, -0.0 if os.environ['STRATA_PLE_Q8_IMAGE']=='1' else 0, 1, 0"))):
            p["binary"].write_text(stub.replace(old, new))
            self.assertNotEqual(self.run_bench(*opts, "--out", str(p["out"].parent / f"bad-image-{i}")), 0)

    def test_ple_q8_transfer_requires_real_contrast(self):
        opts = ["--arm", "ple-q8-transfer"]
        self.assertIn(opts[-1], bench.ARMS)
        self.assertNotEqual(self.run_bench(*opts, "--dry-run"), 0)
        p = self.paths
        stub = self.ple_stub()
        p["binary"].write_text(stub)
        self.assertEqual(self.run_bench(*opts), 0, self.stderr.getvalue())
        report = json.loads((p["out"] / "report.json").read_text())
        for r in report["runs"]:
            self.assertEqual(r["ple_transfer"][0]["bytes"], 4096 * (2176 if r["side"] == "B" else 8192))
        p["binary"].write_text(stub.replace("mode = int(", "mode = 0 if 'STRATA_LOGITS_DUMP' in os.environ else int("))
        self.assertNotEqual(self.run_bench(*opts, "--out", str(p["out"].parent / "quality-fallback")), 0)
        self.assertIn("PLE transfer", self.stderr.getvalue())
        p["binary"].write_text(stub.replace("2, 0, 1, 0", "2, -0.0 if os.environ['STRATA_PLE_Q8_TRANSFER'] == '1' else 0, 1, 0"))
        self.assertNotEqual(self.run_bench(*opts, "--out", str(p["out"].parent / "negative-zero")), 0)
        self.assertIn("changed committed logits", self.stderr.getvalue())

    def test_ple_q8_transfer_mixed_tail_and_invalid_evidence(self):
        chunk = "strata PLE transfer: offset=0 tokens=16384 direct_q8=1 batch=1 side=1 packed=1 bytes=35651584 early=1 host_wait_us=0"
        tail = "strata PLE transfer: offset=16384 tokens=4095 direct_q8=1 batch=1 side=1 packed=0 bytes=33546240 early=0 host_wait_us=21"
        good = chunk + "\n" + tail
        self.assertEqual([r["packed"] for r in bench.ple_transfer(good, "B", 20479)], [1, 0])
        image = "\nstrata PLE image: offset=0 tokens=16384 native=0 f16=0 low=1 expanded=0 fused=7"
        self.assertEqual(bench.ple_transfer(good + image, "B", 20479, image=True)[0]["fused"], 7)
        for bad in ("", image * 2, image.replace("offset=0", "offset=4"), image.replace("16384", "16383"),
                    image.replace("f16=0", "f16=1"), image.replace("fused=7", "fused=0"),
                    image.replace("expanded=0", "expanded=1"), image.replace("fused=7", "fused=16385")):
            with self.subTest(marker=bad), self.assertRaisesRegex(ValueError, "PLE image"):
                bench.ple_transfer(good + bad, "B", 20479, image=True)
        for bad in ("", chunk, tail, good + "\n" + tail, good + "\nstrata PLE transfer: invalid",
                    good.replace("side=1", "side=0"), good.replace("direct_q8=1", "direct_q8=0"),
                    good.replace("batch=1", "batch=0"), good.replace("offset=16384", "offset=16383"),
                    good.replace("35651584", "134217728"), good.replace("packed=0", "packed=1")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "PLE transfer"):
                bench.ple_transfer(bad, "B", 20479)
        with self.assertRaisesRegex(ValueError, "PLE transfer"):
            bench.ple_transfer(good, "A", 20479)

    def test_verify_positions_exclude_rejected_rows(self):
        file = self.paths["out"]
        file.write_bytes(struct.pack("<4iq2f", 0x53474F4C, 1, 2, 0, 1, 0, 0)
                         + struct.pack("<4iq6f", 0x53474F4C, 3, 2, 1, 2, 1, 2, 3, 4, 55, 66)
                         + struct.pack("<4iq2f", 0x53474F4C, 1, 2, 2, 4, 5, 6))
        totals = dict(rounds=3, width=5, accepted=1, drafts=2)
        self.assertEqual([list(row) for row in bench.committed(file, 1, 4, 2, totals)],
                         [[0, 0], [1, 2], [3, 4], [5, 6]])
        with self.assertRaises(ValueError):
            list(bench.committed(file, 1, 5, 2, totals))
        for change in (dict(rounds=4), dict(accepted=2), dict(drafts=3)):
            with self.assertRaises(ValueError):
                list(bench.committed(file, 1, 4, 2, {**totals, **change}))

    def test_final_log_window_may_overshoot_but_only_with_matching_counters(self):
        file = self.paths["out"]
        file.write_bytes(struct.pack("<4iq2f", 0x53474F4C, 1, 2, 0, 1, 0, 0)
                         + struct.pack("<4iq10f", 0x53474F4C, 5, 2, 1, 2, *range(10)))
        totals = dict(rounds=2, width=5, accepted=4, drafts=4)
        self.assertEqual([list(row) for row in bench.committed(file, 1, 3, 2, totals)],
                         [[0, 0], [0, 1], [2, 3]])
        for accepted in (0, 5):
            with self.assertRaises(ValueError):
                list(bench.committed(file, 1, 3, 2, dict(totals, accepted=accepted)))

    def test_arm_contracts(self):
        # The ordered arm intentionally refuses a tiny draft table. Build the
        # real ID count while retaining a small header-only dry-run fixture.
        p = self.paths
        p["vocab"].write_bytes(struct.pack("<95324i", *range(95324)))
        native = bytearray(p["native"].read_bytes())
        output = b"output.weight"
        struct.pack_into("<Q", native, native.index(output) + len(output) + 12, 248320)
        p["native"].write_bytes(native)
        index = p["pack"] / "index.txt"
        index.write_text(index.read_text().replace(" 1024 4 ", " 1024 248320 "))
        for name in ("experts.bin.src.json", "conversions.json"):
            meta = p["pack"] / name
            doc = json.loads(meta.read_text())
            doc["source_sha256"] = [hashlib.sha256(native).hexdigest()]
            if "index_sha256" in doc:
                doc["index_sha256"] = hashlib.sha256(index.read_bytes()).hexdigest()
            meta.write_text(json.dumps(doc))
        for arm in bench.ARMS.keys() - {"mtp-direct-rows", "mtp-round-chain"}:
            self.stdout.seek(0)
            self.stdout.truncate()
            if arm in bench.FIXED_T3_ARMS | bench.PINNED_DECODE_ARMS | bench.PFG_ARMS.keys() | bench.SWIFT_LM_ARMS.keys():
                # Covered by the dedicated pinned-asset fixtures.
                continue
            opts = ["--dry-run", "--arm", arm]
            if arm == "profile":
                candidate = self.paths["profile"].with_name("swift.bin")
                candidate.write_bytes(struct.pack("<4s5IHH", b"STRP", 1, 40, 256, 1, 1, 0, 1))
                opts.extend(["--candidate-profile", str(candidate)])
            if arm == "lt-warm":
                table = self.paths["profile"].with_name("lt.txt")
                table.write_text("STRATA_HIPBLASLT_TUNING_V1 gfx1101 100500\nf16 8192 2048 8192 8192 42\n")
                opts.extend(["--lt-tuning", str(table)])
            if arm == "compute-profile":
                opts.extend(["--compute-card", "card2"])
            if arm == "nibble-layer":
                opts.extend(["--nibble-layer", "4"])
            if arm in ("mtp-q4-ordered", "gdn-replay-prefix", "terminal-verify-commit", "hc-fold-multi", "mtp-fuse-qkv", "mtp-kv-no-inject",
                       "mtp-unused-prob", "hc-input-multi", *bench.HC_R17_MULTI):
                opts.extend(["--max-new", "8"])
            if arm in ("ple-copy", "ple-q8-transfer", "ple-q8-image", "ple-q8-groups", "ple-compact-plan",
                       "ple-dense-read", "mtp-lookup-handoff", "qsa-pair-reload", "h11p-iq3-wide", "gdn-register-l2", "pf-draft-rows", "pf-draft-hc-view"):
                self.paths["tokens"].write_text("2 " * 16386)
            if arm in bench.STREAMED_KV_ARMS - {"qsa-identity-rows"}:
                self.paths["tokens"].write_text("2 " * 16386)
                opts.extend(["--kv-resident", "8192"])
            restore_tokens = None
            if arm in bench.STRUCTURAL_PREFILL_ARMS:
                restore_tokens = self.paths["tokens"].read_bytes()
                self.paths["tokens"].write_text("2 " * 32768)
                opts.extend(["--expert-cache-slots", "4000", "--max-context", "40960"])
            if arm in ("kv-paged-prefill", "kv-page-candidates", "hc-up-exact-q8", "hc-up-compact-q8",
                       "gdn-replay-prefix", "terminal-verify-commit", "hc-fold-once", "hc-fold-multi",
                       "mtp-unused-prob", "hc-input-once", "hc-input-multi", *bench.HC_R17_T1, *bench.HC_R17_MULTI):
                opts.extend(["--expert-cache-slots", "4000"])
            if arm == "mtp-fuse-qkv":
                opts.extend(["--expert-cache-slots", "4000"])
            if arm == "qsa-identity-rows":
                opts.extend(["--kv-resident", "8192"])
            if arm in {"mtp-kv-no-inject", "qsa-merge-owner"}:
                restore_tokens = self.paths["tokens"].read_bytes()
                self.paths["tokens"].write_text("2 " * 8192)
                opts.extend(["--expert-cache-slots", "4000", "--max-context", "16384"])
            if arm == "qsa-score-slab":
                opts.extend(["--expert-cache-slots", "4000", "--max-context", "131072"])
            rc = self.run_bench(*opts)
            if restore_tokens is not None:
                self.paths["tokens"].write_bytes(restore_tokens)
            self.assertEqual(rc, 0, (arm, self.stderr.getvalue()))
            plan = json.loads(self.stdout.getvalue())
            a, b = (plan["commands"][side] for side in "AB")
            self.assertEqual("--mtp-q4" in a, arm in ("q4-packed", "mtp-q4-ordered"))
            self.assertEqual("--mtp-q4" in b, arm in ("q4-packed", "q4-head", "mtp-q4-ordered"))
            self.assertEqual(a == b, arm not in ("profile", "q4-head", "compute-profile", "spec-2", "spec-4"))
            self.assertEqual(plan["env"]["A"] == plan["env"]["B"], arm in ("profile", "q4-head", "compute-profile", "spec-2", "spec-4"))
            if arm == "gdn-replay-prefix":
                self.assertIn("--spec-split", a)
                for flag, value in (("--suffix-draft", "0"), ("--mtp-max-t", "3"), ("--lookup-max-t", "0"),
                                    ("--adapt-every", "0"), ("--adapt-swaps", "0")):
                    self.assertEqual(a[a.index(flag) + 1], value)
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
        with patch.object(bench, "swap", return_value=(0, 0, 0)), patch.object(bench, "swap_used_kib", side_effect=[0, 256]):
            self.assertEqual(bench.main(self.args + ["--out", str(self.paths["out"].with_name("swap-grow"))]), 1)
        self.assertIn("SwapUsed grew", self.stderr.getvalue())

        # Structured gates reporting including Needle 3/3.
        with patch.object(bench, "swap", return_value=(0, 0, 0)), patch.object(bench, "swap_used_kib", return_value=0):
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
