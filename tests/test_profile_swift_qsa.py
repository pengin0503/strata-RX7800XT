"""Public rocprofv3 CSV shapes, synthetic clocks/dispatches only."""
from collections import Counter
import csv
import random
from pathlib import Path
import tempfile
import unittest

from tools import profile_swift_qsa as prof

PID = 717
TAG = "0123456789abcdef"
AGENT = "Agent 4"
MARKER = "Domain Function Process_Id Thread_Id Correlation_Id Start_Timestamp End_Timestamp".split()
KERNEL = ("Kind Agent_Id Queue_Id Stream_Id Thread_Id Dispatch_Id Kernel_Id Kernel_Name Correlation_Id "
          "Start_Timestamp End_Timestamp LDS_Block_Size Scratch_Size VGPR_Count Accum_VGPR_Count SGPR_Count "
          "Workgroup_Size_X Workgroup_Size_Y Workgroup_Size_Z Grid_Size_X Grid_Size_Y Grid_Size_Z").split()
COPY = "Kind Direction Stream_Id Source_Agent_Id Destination_Agent_Id Correlation_Id Start_Timestamp End_Timestamp".split()


def emit(folder, name, rows):
    with (folder / f"{PID}_{name}_trace.csv").open("w", newline="") as f:
        csv.writer(f).writerows(rows)


def kernel(index, name, start, end, grid, wg=256):
    name = "void strata::kernels::(anonymous namespace)::" + name + "(float*, int)"
    return ["KERNEL_DISPATCH", AGENT, 2, 1, PID, index, 35, name, index, start, end, 0, 0, 32, 0, 58,
            wg, 1, 1, grid[0] * wg, grid[1], grid[2]]


def records(rows, side):
    markers, kernels = [MARKER.copy()], [KERNEL.copy()]
    copies = [COPY.copy(), ["MEMORY_COPY", "MEMORY_COPY_HOST_TO_DEVICE", 0, "Agent 0", AGENT, 1, 1, 3]]
    dispatch = 0
    for i, (first, t, _, suffix) in enumerate(rows, 1):
        when = i * 10000
        if i == 1 or first >= 1024 * ((rows[i-2][0] // 1024) + 1):
            phase = ["MARKER_CORE_API", f"strata.swift.{TAG}.phase.{first+1}", PID, PID, i, when, None]
            markers.append(phase)
        phase[-1] = when + 9000
        markers.append(["MARKER_CORE_API", f"strata.swift.{TAG}.verify.{i}.{first}.{t}.{suffix}",
                        PID, PID, i + 9000, when + 100, when + 7000])
        for layer in range(10):
            stamp = when + 200 + 400 * layer
            for name, lo, hi, grid, wg in [
                ("block_scores_multi_kernel", 0, 70, (256, 1, 1), 256),
                ("kv_append_q8_x4_kernel<true>", 20, 80, (2, 2, 2*t), 32),
                (f"block_topk_reg_kernel<11, {'true' if side == 'B' else 'false'}>", 80, 140, (t, 1, 1), 1024),
                ("attn_chunk_kernel<1, false>", 140, 230, (33, 2, t), 256),
                ("attn_merge_v2_kernel<4>", 230, 260, (16, t, 1), 64),
            ]:
                dispatch += 1
                kernels.append(kernel(dispatch, name, stamp + lo, stamp + hi, grid, wg))
        # Same attention symbol as the verifier, but launched during draft.
        dispatch += 1
        kernels.append(kernel(dispatch, "attn_chunk_kernel<1, false>", when + 7300, when + 7400, (32, 2, 1)))
        copies.append(["MEMORY_COPY", "MEMORY_COPY_HOST_TO_DEVICE", 0, "Agent 0", AGENT,
                       i, when + 210, when + 235])
    return markers, kernels, copies


class Profile(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.rows = [(1, 3, 2, 0), (4, 5, 1, 1)]
        self.bins = [dict(first_token=2, last_token=6, tokens=5, rounds=2, round_us=2)]

    def analyze(self, edit=lambda m, k, c: None):
        markers, kernels, copies = records(self.rows, "B")
        edit(markers, kernels, copies)
        # ROCm may flush trace entries out of timestamp order.
        for name, rows in zip(("marker_api", "kernel", "memory_copy"), (markers, kernels, copies)):
            emit(self.path, name, [rows[0], *rows[:0:-1]])
        return prof.analyze(self.path, PID, TAG, "B", self.rows, self.bins)[0]

    def test_exact_union_including_out_of_order_simultaneous_events(self):
        result = self.analyze()
        self.assertEqual(result["observed_union_ns"], 5400)
        self.assertEqual(result["dispatch_resources"]["qsa_score"], {"Scratch_Size": 0, "VGPR_Count": 32})
        self.assertEqual(result["categories"]["qsa_score"]["union_ns"], 1400)
        self.assertEqual(result["categories"]["qsa_score"]["solo_ns"], 380)
        self.assertEqual(result["categories"]["qsa_topk"]["events"], 20)
        self.assertEqual(result["categories"]["qsa_attn"]["union_ns"], 2400)
        self.assertEqual(result["categories"]["other"]["union_ns"], 200)
        self.assertEqual(result["categories"]["copy_h2d"]["union_ns"], 50)
        self.assertEqual(result["mtp"]["accepted"], 2)
        self.assertEqual(result["suffix"]["accepted"], 1)
        self.assertEqual(result["verified_rows"], 8)

    def test_activity_transitions_match_brute_union_solo_and_event_counts(self):
        rng = random.Random(41)
        for high in (0, (1 << 26) - 120, (1 << 48) - 79):
            intervals = [(rng.choice(prof.CATEGORIES), high + p, high + q)
                         for p, q in (sorted((rng.randrange(250), rng.randrange(250)))
                                      for _ in range(196))]
            rng.shuffle(intervals)
            timeline = prof.Timeline()
            for event in intervals:
                timeline.add(*event)
            calls = Counter(kind for kind, _, _ in intervals)
            union, solo, observed = Counter(), Counter(), 0
            for time_ns in range(high, high + 250):
                active = {kind for kind, start, stop in intervals if start <= time_ns < stop}
                observed += bool(active)
                union.update(active)
                if len(active) == 1:
                    solo.update(active)
            expected = {kind: {"events": calls[kind], "union_ns": union[kind], "solo_ns": solo[kind]}
                        for kind in prof.CATEGORIES if calls[kind]}
            self.assertEqual(timeline.report(), {"observed_union_ns": observed, "categories": expected})

    def test_reversed_interval_fails_at_first_unpaired_stop(self):
        timeline = prof.Timeline()
        timeline.add("qsa_attn", 10, 5)
        with self.assertRaisesRegex(ValueError, "stop without start"):
            timeline.report()

    def test_no_evidence_without_matching_anchors_shapes_and_domains(self):
        for change in (
            lambda m,k,c: m[1].__setitem__(2, 5),
            lambda m,k,c: m[2].__setitem__(3, 3),
            lambda m,k,c: m[1].__setitem__(1, f"strata.swift.{TAG}.phase.1"),
            lambda m,k,c: m[2].__setitem__(-1, 21000),
            lambda m,k,c: m.pop(),
            lambda m,k,c: m.append(m[1]),
            lambda m,k,c: k[0].__setitem__(-1, "Kernel_Name"),
            lambda m,k,c: k.pop(1),
            lambda m,k,c: k.pop(3),
            lambda m,k,c: k[2].__setitem__(5, k[1][5]),
            lambda m,k,c: k[2].__setitem__(7, "moe_topk_kernel"),
            lambda m,k,c: k[4].__setitem__(9, 10001),
            lambda m,k,c: k[3].__setitem__(7, "block_topk_reg_kernel<11, false>"),
            lambda m,k,c: k[3].__setitem__(-3, 1024),
            lambda m,k,c: k[4].__setitem__(1, "Agent 9"),
            lambda m,k,c: k[1].__setitem__(12, "48"),  # no mixing unlike scorer metadata
            lambda m,k,c: k[1].__setitem__(13, "unavailable"),
            lambda m,k,c: k[5].__setitem__(9, "10000.5"),
            lambda m,k,c: k[5].__setitem__(10, "40000"),
            lambda m,k,c: c[2].__setitem__(4, "Agent 9"),
            lambda m,k,c: c.clear() or c.append(COPY),
            lambda m,k,c: c[1].append(3),
        ):
            with self.subTest(line=change.__code__.co_firstlineno), self.assertRaises(ValueError):
                self.analyze(change)

    def test_missing_copy_observations_not_proof_of_zero(self):
        result = self.analyze(lambda m,k,c: c.__delitem__(slice(2, None)))
        self.assertNotIn("copy_h2d", result["categories"])

    def test_bursts_stay_whole_across_tick_rollover_and_repeated_symbols(self):
        t = prof.Timeline()
        center = 3_000_000 << 26
        # One class overlaps itself, two different classes share part of the phase.
        t.add("other", center + 1, center + 5)
        t.add("qsa_score", center - 10, center)
        t.add("qsa_score", center - 5, center + 3)
        report = t.report()
        self.assertEqual(report["observed_union_ns"], 15)
        self.assertEqual(report["categories"]["qsa_score"], {"events": 2, "union_ns": 13, "solo_ns": 11})
        self.assertEqual(prof.classify("void unrelated(int, block_scores_multi_kernel*)", "A"), "other")
        for side, word in (("A", "false"), ("B", "true")):
            self.assertEqual(prof.classify(f"void strata::kernels::block_topk_reg_kernel<11, {word}>()", side), "topk")

    def test_special_profiles_reject_baseline_and_wrong_side(self):
        prefix = "void strata::kernels::block_topk_reg_kernel<11, true>()"
        for arm, name in (("shelf-qsa-wave", "shelf_wave"), ("qsa-compact", "compact")):
            candidate = f"void strata::kernels::block_topk_{name}_kernel(float*, int*)"
            self.assertEqual(prof.classify(prefix, "A", arm), "topk")
            self.assertEqual(prof.classify(candidate, "B", arm), "topk")
            for fn, side, test_arm in ((candidate, "A", arm), (candidate, "B", "qsa-prefix"),
                                       (prefix, "B", arm)):
                with self.assertRaises(ValueError):
                    prof.classify(fn, side, test_arm)

    def test_wave_rank_profile_requires_compact_baseline_and_exact_rank_kernel(self):
        compact = "void strata::kernels::block_topk_compact_kernel(float*, int*)"
        rank = compact.replace("compact", "wave_rank")
        self.assertEqual(prof.classify(compact, "A", "qsa-wave-rank"), "topk")
        self.assertEqual(prof.classify(rank, "B", "qsa-wave-rank"), "topk")
        for fn, side, arm in ((compact, "B", "qsa-wave-rank"), (rank, "A", "qsa-wave-rank"),
                              (rank, "B", "qsa-compact"), ("block_topk_reg_kernel<11,true>()", "A", "qsa-wave-rank")):
            with self.assertRaises(ValueError):
                prof.classify(fn, side, arm)

    def test_matched_profile_separate_from_suite(self):
        self.matched_profile(False)

    def test_session3_wave_rank_profile_uses_three_rows_without_suffix(self):
        self.matched_profile(True)

    def matched_profile(self, session3):
        import json
        import subprocess
        from unittest.mock import patch
        if __package__:
            from . import test_bench_swift_long as fixtures
        else:
            import test_bench_swift_long as fixtures

        f = fixtures.SwiftLong()
        self.addCleanup(f.doCleanups)
        f.setUp()
        p = f.paths
        p["binary"].write_text(fixtures.ENGINE.replace("STRATA_VERIFY_FUSED_GUARD", "STRATA_QSA_PREFIX") + """
print('strata generate: GPU 0: AMD Radeon RX 7800 XT (gfx1101)', file=sys.stderr)
print('strata: Swift phases', os.environ['STRATA_SWIFT_PHASE_ID'], 'pid=717 (synchronized diagnostic only)', file=sys.stderr)
print('qsa topk: gfx1101 prefix register<11> selected stride=10242', file=sys.stderr)
""")
        args = f.args[:-2] + ["--arm", "qsa-prefix"]
        if session3:
            inplace, _ = fixtures.fixtures.SwiftBench.setup_inplace(f, 95324)
            args = f.args[:-2] + list(inplace) + ["--session3-controls", "--arm", "qsa-wave-rank"]
            engine = p["binary"].read_text().replace("rounds of 5", "rounds of 3").replace(
                "0.8 0.5 0.0 0.0", "0.8 0.5").replace("[1, 0, 0, 0, 0]", "[1, 0, 0]").replace(
                "print('qsa topk: gfx1101 prefix register<11> selected stride=10242', file=sys.stderr)", "")
            p["binary"].write_text(engine + """
assert arg('--suffix-draft') == '0' and arg('--spec') == '3'
assert os.environ['STRATA_QSA_WAVE_RANK'] == '1'
print('qsa topk: gfx1101 wave-rank register<11> selected stride=10242', file=sys.stderr)
print('strata generate: experts via mmap (--mmap-experts; the GGUF shards in place, no experts.bin)', file=sys.stderr)
print('strata mtp: draft layer loaded (native Q4_K/Q4_K), 200 MiB', file=sys.stderr)
print('strata generate: cap-aware cache room 9600 MiB after 32 MiB pending', file=sys.stderr)
print('strata generate: expert cache 4000 slots, 9.00 GiB of VRAM; policy is', file=sys.stderr)
print('strata generate: pre-filled 4000 of 4000 slots from the profile in 0.1 s (4000 MB/s); slot 0 verified', file=sys.stderr)
print('strata generate: resident RAM mode: 1.00 GiB of experts in RAM (locked), 4000 in the GPU cache; adaptive swaps off', file=sys.stderr)
""")
        suite = prof.suite
        _, _, plan = suite.prepare(suite.argument_parser().parse_args(args), {})
        ref = self.path / "suite.json"
        plan.update(status="measured; timing screen only", runtime={"engine_gpu": "0: AMD Radeon RX 7800 XT (gfx1101)"},
                    quality_kl={c["name"]: [0.0]*8 for c in plan["plan"]})
        if session3:
            plan["runtime"]["expert_placement"] = dict(slots=4000, gpu_gib=9., ram_gib=1.,
                                                         ram_mode="locked", adaptive_swaps=False)
        digest = suite.id_digest([i % 23 for i in range(2048)])
        control = {
            "speculation": {"rounds": 684, "width": 3 if session3 else 5, "accepted": 1365, "drafts": 1365},
            "accepted_per_round": [1, 1, 682] if session3 else [1, 1, 682, 0, 0],
            "draft_sources": {"mtp": {"offered": 1365, "accepted": 1365},
                              "suffix": {"rounds": 0, "offered": 0, "accepted": 0}},
            "prefill_chunks": None,
        }
        plan["cases"]["long_2048"] = {"output_sha256_le_i32": digest, "trace_controls": dict(A=control, B=control)}
        ref.write_text(json.dumps(plan))
        args += ["--side", "B", "--reference-suite", str(ref), "--max-new", "2048"]
        real_run = subprocess.run

        def run(argv, **kwargs):
            self.assertEqual(argv[0], "rocprofv3")
            self.assertIn("--memory-copy-trace", argv)
            self.assertEqual(argv[argv.index("--")+1:], plan["plan"][3]["commands"]["B"])
            self.assertEqual(kwargs["env"]["STRATA_VERIFY_ROCTX"], "1")
            self.assertEqual(kwargs["env"]["STRATA_QSA_PREFIX"], "1")
            folder = Path(argv[argv.index("-d")+1])
            folder.mkdir(exist_ok=True)
            result = real_run(argv[argv.index("--")+1:], **kwargs)
            rows = [(i, min(3, 2049 - i), min(2, 2048 - i), 0) for i in range(1, 2048, 3)]
            for name, data in zip(("marker_api", "kernel", "memory_copy"), records(rows, "B")):
                if session3 and name == "kernel":
                    for row in data[1:]:
                        row[7] = row[7].replace("block_topk_reg_kernel<11, true>", "block_topk_wave_rank_kernel")
                emit(folder, name, data)
            return result

        with patch.object(prof.bench, "swap", return_value=(0, 0, 0)), \
                patch.object(prof.bench, "swap_used_kib", return_value=0), \
                patch.object(prof.secrets, "token_hex", return_value=TAG), \
                patch.object(prof.subprocess, "run", side_effect=run) as launch:
            self.assertEqual(prof.main(args + ["--dry-run"]), 0, f.stderr.getvalue())
            self.assertFalse(p["out"].exists())
            self.assertEqual(prof.main(args), 0, f.stderr.getvalue())
            report = json.loads((p["out"] / "phases.json").read_text())
            self.assertFalse(report["adoption"])
            self.assertEqual([b["first_token"] for b in report["phases"]], [2, 1025])
            self.assertEqual(report["output_sha256_le_i32"], digest)
            self.assertEqual(report["trace_control"], control)
            self.assertNotIn("decode_ms", report)
            self.assertEqual(json.loads(ref.read_text()), plan)
            (p["mtp"] / "experts.bin").write_bytes(b"z")
            self.assertNotEqual(prof.main(args + ["--out", str(self.path / "different")]), 0)
            self.assertEqual(launch.call_count, 1)
