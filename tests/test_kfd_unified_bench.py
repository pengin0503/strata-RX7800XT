"""Hardware-free tests for the unified KFD benchmark report and gates."""

from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import json
import hashlib
import importlib.util
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from tools import kfd_unified_bench as bench


class CompareReportsTest(unittest.TestCase):
    def setUp(self):
        self.report = {
            "schema_version": 2,
            "workload_sha256": "a" * 64,
            "hashes": {"model": "b" * 64, "draft_model": "c" * 64},
            "fixed": [{"id": "r0", "output_sha256": "d" * 64, "peak_vram_mib": 15000, "finish_reason":"length",
                       "prefill_tok":4,"decode_tok":79,"prefill_ms":2,"decode_ms":790,
                       "prefill_tok_s":2000,"decode_tok_s":100}],
            "fixed_aggregate": {"decode_summed_tok_s": 100},
        }

    def test_completed_gen3_relay_receipt(self):
        line = ("[HETERO 2GPU RECEIPT] scope=batch completed_steps=20 "
                "completed_nv_h2d_bytes=1024 completed_nv_d2h_bytes=2048 "
                "omitted_tail_layers=2 omitted_relay_bytes=512")
        r = bench.parse_relay_receipt("other diagnostic\n" + line + "\n", "batch", 12)
        self.assertEqual(r["logical_relay_bytes_per_output_token_whole_process"],256)
        self.assertEqual(r["omitted_relay_bytes"],512)
        self.assertIsNone(bench.parse_relay_receipt(line,"batch",None)["logical_relay_bytes_per_output_token_whole_process"])
        for invalid in ("",line+"\n"+line,line+" trailing",line.replace("steps=20","steps=0"),
                        line.replace("layers=2","layers=0"),
                        line.replace("bytes=1024","bytes=18446744073709551616")):
            self.assertIsNone(bench.parse_relay_receipt(invalid,"batch",12))
        self.assertIsNone(bench.parse_relay_receipt(line,"single",12))

    def test_relay_ab_only_compares_complete_matched_workload(self):
        line = ("[HETERO 2GPU RECEIPT] scope=batch completed_steps=20 "
                "completed_nv_h2d_bytes={} completed_nv_d2h_bytes=2048 "
                "omitted_tail_layers=0 omitted_relay_bytes=0")
        case = {**self.report["fixed"][0], "prefill_tok":4,"prefill_ms":2,"prefill_tok_s":2000,
                "decode_tok":7,"decode_ms":7,"decode_tok_s":1000}
        def report(n):
            return {**self.report,"fixed":[case],"execution_mode":"single_load",
                    "relay_receipts":{"batch":bench.parse_relay_receipt(line.format(n),"batch",8)}}
        base,cand=report(1024),report(512)
        diff=bench.compare_ab_reports(base,cand)
        self.assertEqual(diff["logical_nv_h2d_bytes_per_output_token"],{"base":128,"cand":64,"delta_pct":-50})
        self.assertEqual(diff["logical_nv_d2h_bytes_per_output_token"]["delta_pct"],0)
        for mismatch in ({"workload_sha256":"f"*64},{"relay_receipts":{"batch":None}},
                         {"relay_receipts":{"batch":{**cand["relay_receipts"]["batch"],"output_tokens":7}}}):
            self.assertIsNone(bench.compare_ab_reports(base,{**cand,**mismatch})["logical_nv_h2d_bytes_per_output_token"]["delta_pct"])

    def test_round_work_distinguishes_acceptance_from_round_time(self):
        # Wave 4E/4F numbers, used only as a deterministic arithmetic test.
        a = {**self.report["fixed"][0], "prefill_tok": 247999,
             "prefill_ms": 64508.0, "prefill_tok_s": 3844.47,
             "decode_tok": 256, "decode_ms": 1408.8, "decode_tok_s": 181.72,
             "spec_rounds": 79, "finish_reason": "length"}
        b = {**a, "decode_ms": 2023.8, "decode_tok_s": 126.49, "spec_rounds": 117}
        ra, rb = bench.aggregate_reported_round_work([a]), bench.aggregate_reported_round_work([b])
        self.assertGreater(ra["decode_tokens_per_reported_round"], rb["decode_tokens_per_reported_round"])
        self.assertGreater(ra["decode_wall_ms_per_reported_round"], rb["decode_wall_ms_per_reported_round"])
        self.assertAlmostEqual(rb["decode_tokens_per_reported_round"] * 1000 /
                               rb["decode_wall_ms_per_reported_round"], 126.49, places=2)
        base = {**self.report, "fixed": [a], "execution_mode": "single_load"}
        cand = {**base, "fixed": [b]}
        diff = bench.compare_ab_reports(base, cand)
        self.assertTrue(diff["fixed_round_work"]["comparable"])
        self.assertIn("reported round", bench.format_ab_markdown(diff))
        for mod in ({"finish_reason": "stop"}, {"decode_tok": 34}, {"spec_rounds": 0},
                    {"spec_rounds": True}, {"spec_rounds": None}, {"decode_ms": float("nan")}):
            with self.subTest(mod=mod):
                altered = {**cand, "fixed": [{**b, **mod}]}
                self.assertFalse(bench.compare_ab_reports(base, altered)["fixed_round_work"]["comparable"])
        self.assertIsNone(bench.aggregate_reported_round_work([a, {**b, "spec_rounds": None}]))

    def test_gpu2_plan_uses_only_startup_log(self):
        log = ("[HETERO 2GPU] Primary=RX 7800 XT (gfx1101) | Secondary=RTX 3060 sm_86 "
               "| FFN split: I_amd=14336 (71.8%) / I_nv=5632 (28.2%, 22/78 blks) | verify_d2h=fp16\n")
        self.assertEqual(bench.parse_gpu2_plan(log), "cuda 22/78 FP16")
        self.assertIsNone(bench.parse_gpu2_plan("Output: matched\n" + log))
        fallback = "[HETERO 2GPU] --gpu2 auto: no CUDA device found, falling back to 1-GPU RX 7800 XT"
        self.assertEqual(bench.parse_gpu2_plan(fallback), "off")

    def test_gpu2_process_energy_delta_requires_comparable_runs(self):
        def measured(joules):
            record = {"id": "batch", "output_tokens": 80, "gpu_energy_j_estimate": joules}
            return {**self.report, "execution_mode": "single_load", "gpu2": "cuda",
                    "process_energy": bench.summarize_process_energy([record])}
        base, cand = measured(100), measured(80)
        diff = bench.compare_ab_reports(base, cand)
        self.assertEqual(diff["process_gpu_j"]["delta_pct"], -20.0)
        self.assertEqual(diff["process_output_tok_per_gpu_j"]["delta_pct"], 25.0)
        self.assertIn("0.800 | 1.000 | +25.00%", bench.format_ab_markdown(diff))
        for changed in ({"execution_mode": "isolated"}, {"workload_sha256": "0" * 64},
                        {"process_energy": None}, {"process_energy": {"scope": "decode"}},
                        {"fixed": []}, measured(None)):
            with self.subTest(changed=changed):
                diff = bench.compare_ab_reports(base, {**cand, **changed})
                self.assertIsNone(diff["process_gpu_j"]["delta_pct"])
                self.assertIsNone(diff["process_output_tok_per_gpu_j"]["delta_pct"])
                self.assertNotIn("+25.00%", bench.format_ab_markdown(diff))

    def test_legacy_decode_only_numerator_is_not_compared_as_total_output(self):
        energy = bench.summarize_process_energy([{"id": "batch","output_tokens": 11, "gpu_energy_j_estimate": 2}])
        old = {**energy, "output_tokens": 10, "output_tokens_per_gpu_joule_estimate": 5}
        old.pop("token_basis", None)
        base = {**self.report, "fixed":[dict(self.report["fixed"][0],decode_tok=10)],
                "execution_mode": "single_load", "process_energy": old}
        diff = bench.compare_ab_reports(base, {**base, "process_energy": energy})
        self.assertIsNone(diff["process_output_tok_per_gpu_j"]["delta_pct"])
        self.assertEqual(diff["process_gpu_j"]["delta_pct"], 0.0)

    def test_gpu2_comparison_distinguishes_auto_splits_and_missing_samples(self):
        base = {**self.report, "gpu2": "auto", "gpu2_plans": {"batch": "cuda 22/78 FP16"}}
        cand = {**base, "gpu2_plans": {"r0": "cuda 22/78 FP16", "r1": "cuda 23/78 FP16"}}
        md = bench.format_ab_markdown(bench.compare_ab_reports(base, cand))
        self.assertIn("cuda 22/78 FP16", md)
        self.assertIn("cuda 23/78 FP16", md)
        self.assertIn("| Peak NV VRAM (MiB) | - | - | - |", md)
        cand["fixed"] = [{"id": "r0", "peak_nv_vram_mib": 3210.5}]
        base["fixed"] = [{"id": "r0", "peak_nv_vram_mib": 3110.5}]
        md = bench.format_ab_markdown(bench.compare_ab_reports(base, cand))
        self.assertIn("| Peak NV VRAM (MiB) | 3110.5 | 3210.5 | - |", md)  # unmatched timing/output
        cand["fixed"].append({"id": "r1", "peak_nv_vram_mib": None, "hetero_nv_vram_mib": 3500})
        diff = bench.compare_ab_reports(base, cand)
        self.assertIsNone(diff["sampled_nv_vram_mib"]["cand"])
        self.assertEqual(diff["peak_nv_vram_mib"], 3500)
        self.assertIn("| Peak NV VRAM (MiB) | 3110.5 | - | - |", bench.format_ab_markdown(diff))

    def test_asymmetric_case_lists_count_unpaired_cases(self):
        for base, cand in (
            (self.report, {**self.report, "chat": [{"id": "c0", "output_sha256": "d" * 64}]}),
            ({**self.report, "chat": [{"id": "c0", "output_sha256": "d" * 64}]}, self.report),
        ):
            with self.subTest(base=base, cand=cand):
                result = bench.compare_ab_reports(base, cand)
                self.assertEqual(result["hash_parity"], "1/2")
                self.assertFalse(result["hash_parity_ok"])

    def test_duplicate_ids_and_absent_or_invalid_hashes_cannot_match(self):
        for rows in (
            self.report["fixed"] * 2,
            [{"id": "r0"}],
            [{"id": "r0", "output_sha256": "not a digest"}],
        ):
            with self.subTest(rows=rows):
                malformed = {**self.report, "fixed": rows}
                result = bench.compare_ab_reports(malformed, malformed)
                self.assertEqual(result["hash_parity"], "0/1")
                self.assertFalse(result["hash_parity_ok"])

    def test_case_in_another_suite_is_unpaired(self):
        cand = {**self.report, "fixed": [], "chat": self.report["fixed"]}
        result = bench.compare_ab_reports(self.report, cand)
        self.assertEqual(result["hash_parity"], "0/1")
        self.assertFalse(result["hash_parity_ok"])

    def test_matching_hashes_on_different_workloads_do_not_verify_parity(self):
        cand = {**self.report, "workload_sha256": "e" * 64}
        result = bench.compare_ab_reports(self.report, cand)
        self.assertFalse(result["hash_parity_ok"])
        self.assertFalse(result["workload_match"])

    def test_legacy_workload_can_be_reported_without_verifying_parity(self):
        legacy = dict(self.report)
        del legacy["workload_sha256"]
        result = bench.compare_ab_reports(legacy, legacy)
        self.assertEqual(result["hash_parity"], "1/1")
        self.assertFalse(result["hash_parity_ok"])
        self.assertIsNone(result["workload_match"])
        self.assertIn("unverified", bench.format_ab_markdown(result))

    def test_deliberate_model_changes_still_report_throughput(self):
        cand = {
            **self.report,
            "hashes": {**self.report["hashes"], "model": "e" * 64},
            "fixed_aggregate": {"decode_summed_tok_s": 125},
        }
        result = bench.compare_ab_reports(self.report, cand)
        self.assertIsNone(result["fixed_decode_tok_s"]["delta_pct"])
        self.assertEqual(result["fixed_decode_tok_s"]["base"],100.0)
        self.assertTrue(result["workload_match"])
        self.assertFalse(result["model_hashes_match"])
        self.assertFalse(result["hash_parity_ok"])

    def test_unavailable_vram_is_rendered_as_unavailable(self):
        cand = {**self.report, "fixed": [{"id": "r0", "output_sha256": "d" * 64, "peak_vram_mib": 0}]}
        result = bench.compare_ab_reports(self.report, cand)
        self.assertIsNone(result["peak_amd_vram_mib"]["cand"])
        self.assertIn("| Peak AMD VRAM (MiB) | 15000.0 | - | - |", bench.format_ab_markdown(result))

    def test_compares_median_startup_separately_from_generation(self):
        report = {**self.report, "execution_mode": "isolated"}
        base = {**report, "load_repack_ib_s": {"r0": 15.0, "r1": 2.5, "r2": 2.0}}
        cand = {**report, "load_repack_ib_s": {"r0": 2.0, "r1": 2.0, "r2": 1.0}}
        diff = bench.compare_ab_reports(base, cand)
        self.assertEqual(diff.get("median_load_repack_ib_s"), {"base": 2.5, "cand": 2.0})
        self.assertIn("| Median load+repack+IB (s) | 2.500 | 2.000 | -0.500 s |", bench.format_ab_markdown(diff))
        self.assertEqual(diff["fixed_decode_tok_s"]["delta_pct"], 0.0)

    def test_unavailable_startup_preserves_missing_or_incomplete_measurements(self):
        incomplete = {**self.report, "load_repack_ib_s": {"r0": 2.0, "r1": None}}
        diff = bench.compare_ab_reports(self.report, incomplete)
        self.assertEqual(diff.get("median_load_repack_ib_s"), {"base": None, "cand": None})
        self.assertIn("| Median load+repack+IB (s) | - | - | - |", bench.format_ab_markdown(diff))

    def test_startup_delta_requires_known_matching_execution_modes(self):
        for left, right in [("single_load", "isolated"), (None, None)]:
            with self.subTest(left=left, right=right):
                base = {**self.report, "execution_mode": left, "load_repack_ib_s": {"batch": 3.0}}
                cand = {**self.report, "execution_mode": right, "load_repack_ib_s": {"r0": 2.0}}
                diff = bench.compare_ab_reports(base, cand)
                self.assertIn("| Median load+repack+IB (s) | 3.000 | 2.000 | - |", bench.format_ab_markdown(diff))


class TelemetryTest(unittest.TestCase):
    def test_missing_or_zero_vram_cannot_pass(self):
        for vram_peak in ({}, {"vram_bytes": 0}):
            with self.subTest(vram_peak=vram_peak):
                rows = bench.parse_batch_jsonl_records(
                    '{"id": "r0", "output_text": ""}',
                    peak={**vram_peak, "pswpin_delta": 0, "pswpout_delta": 0},
                    max_vram_mib=15872,
                    expect_substr_by_id={},
                )
                self.assertIsNone(rows[0]["peak_vram_mib"])
                self.assertFalse(rows[0]["vram_ok"])
                self.assertFalse(bench.evaluate_run_gates(rows)["vram_ok"])

    def test_vram_gate_checks_limit_before_rounding(self):
        rows = bench.parse_batch_jsonl_records(
            '{"id": "r0", "output_text": ""}',
            peak={"vram_bytes": 15872 * 1024**2 + 1, "pswpin_delta": 0, "pswpout_delta": 0},
            max_vram_mib=15872,
            expect_substr_by_id={},
        )
        self.assertFalse(rows[0]["vram_ok"])
        self.assertFalse(bench.evaluate_run_gates(rows)["vram_ok"])

    def test_fractional_vram_limit_uses_the_observed_value_in_both_gates(self):
        limit = 15872.008
        rows = bench.parse_batch_jsonl_records(
            '{"id": "r0", "output_text": ""}',
            peak={"vram_bytes": 15872 * 1024**2 + 6144, "pswpin_delta": 0, "pswpout_delta": 0},
            max_vram_mib=limit,
            expect_substr_by_id={},
        )
        self.assertTrue(rows[0]["vram_ok"])
        self.assertTrue(bench.evaluate_run_gates(rows, max_vram_mib=limit)["vram_ok"])

    def test_unknown_swap_and_counter_resets_cannot_become_zero_swap(self):
        for counters in ({"pswpin_delta": 0}, {"pswpin_delta": 1, "pswpout_delta": -1}):
            with self.subTest(counters=counters):
                rows = bench.parse_batch_jsonl_records(
                    '{"id": "r0", "output_text": ""}',
                    peak={"vram_bytes": 100 * 1024**2, **counters},
                    max_vram_mib=15872,
                    expect_substr_by_id={},
                )
                self.assertIsNone(rows[0]["swap_delta"])
                self.assertFalse(rows[0]["swap_ok"])
                self.assertFalse(bench.evaluate_run_gates(rows)["swap_ok"])

    def test_run_gates_require_observations(self):
        for rows in ([], [{}]):
            with self.subTest(rows=rows):
                self.assertEqual(bench.evaluate_run_gates(rows), {"vram_ok": False, "swap_ok": False})

    def test_missing_vmstat_counter_is_not_a_zero_reading(self):
        with patch.object(pathlib.Path, "read_text", return_value="pgfault 100\npswpin 0\n"):
            self.assertEqual(bench.read_pswp(), {"pswpin": 0})

    def test_batch_requires_explicit_output_text(self):
        with self.assertRaises(ValueError):
            bench.parse_batch_jsonl_records(
                '{"id": "r0"}',
                peak={"vram_bytes": 100 * 1024**2, "pswpin_delta": 0, "pswpout_delta": 0},
                max_vram_mib=15872,
                expect_substr_by_id={},
            )

    def test_large_generated_text_digest_exact_and_bounded(self):
        import tracemalloc
        text="日本語\r\n🙂"*400000
        expected=hashlib.sha256(text.encode("utf-8")).hexdigest()
        tracemalloc.start();result=bench.hash_output_text(text);peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
        self.assertEqual(result,expected)
        self.assertLess(peak,2*1024*1024)

    def test_wrap_accepts_only_exact_final_answer_not_thought(self):
        import tracemalloc
        text="思考"*1000000+"</think>\n"+bench.WRAP_ANSWER
        tracemalloc.start();ok=bench.check_wrap(bench.SWA_WINDOW+1,text);peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
        self.assertTrue(ok);self.assertLess(peak,500000)
        self.assertFalse(bench.check_wrap(bench.SWA_WINDOW+1,bench.WRAP_ANSWER+"</think>wrong"))

    def test_batch_preserves_unicode_separators_inside_generated_text(self):
        reply = "一行目\u2028二行目\u2029段落\u0085末尾"
        record = json.dumps({"id": "r0", "output_text": reply}, ensure_ascii=False)
        rows = bench.parse_batch_jsonl_records(
            record + "\n", peak={}, max_vram_mib=15872, expect_substr_by_id={"r0": reply}
        )
        self.assertTrue(rows[0]["needle_ok"])


class CardSelectionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.nodes = pathlib.Path(tmp.name) / "nodes"
        self.drm = pathlib.Path(tmp.name) / "drm"
        self.drm.mkdir()
        self.add_device(1, 100306, 128, "card1")
        self.add_device(2, 110001, 129, "card0")

    def add_device(self, node_id, gfx, minor, card):
        node = self.nodes / str(node_id)
        node.mkdir(parents=True)
        (node / "gpu_id").write_text(str(node_id))
        (node / "properties").write_text(f"gfx_target_version {gfx}\ndrm_render_minor {minor}\n")
        (self.drm / f"renderD{minor}" / "device" / "drm" / card).mkdir(parents=True)

    def test_tracks_gfx1101_instead_of_display_adapter(self):
        self.assertEqual(bench.resolve_card("auto", self.nodes, self.drm), "card0")
        with self.assertRaises(ValueError):
            bench.resolve_card("card1", self.nodes, self.drm)

    def test_no_guess_for_missing_or_ambiguous_topology(self):
        missing = self.nodes / "absent"
        with self.assertRaises(ValueError):
            bench.resolve_card("auto", missing, self.drm)
        self.assertEqual(bench.resolve_card("card3", missing, self.drm), "card3")
        self.add_device(3, 110001, 130, "card2")
        with self.assertRaises(ValueError):
            bench.resolve_card("auto", self.nodes, self.drm)
        self.assertEqual(bench.resolve_card("card2", self.nodes, self.drm), "card2")
        with self.assertRaises(ValueError):
            bench.resolve_card("card*", self.nodes, self.drm)


class ServeStreamTest(unittest.TestCase):
    def run_stream(self, body):
        conn = Mock()
        stream = BytesIO(body)
        stream.status = 200
        status = BytesIO(b'{"status":"ok"}')
        status.status = 200
        conn.getresponse.side_effect = [stream, status]
        with patch.object(bench.http.client, "HTTPConnection", return_value=conn):
            try:
                return bench.run_serve_prefix_bench("http://127.0.0.1:8000", turns=["hello"])
            finally:
                conn.close.assert_called()

    def test_rejects_eof_before_done_even_with_cached_tokens(self):
        with self.assertRaisesRegex(RuntimeError, "DONE"):
            self.run_stream(b'data: {"choices":[{"delta":{"content":"ok"}}],"timings":{"cached_tokens":8}}\n\n')

    def test_rejects_stream_errors_and_empty_ttft(self):
        with self.assertRaisesRegex(RuntimeError, "busy"):
            self.run_stream(b'data: {"error":{"message":"busy"}}\n\ndata: [DONE]\n\n')
        with self.assertRaisesRegex(RuntimeError, "content"):
            self.run_stream(b'data: [DONE]\n\n')

    def test_stream_with_no_space_after_data(self):
        report = self.run_stream(b'data:{"choices":[{"delta":{"content":"ok"}}]}\n\ndata:[DONE]\n\n')
        self.assertEqual(report["turns"][0]["reply_chars"], 2)

    def test_prefix_reuse_needs_valid_observed_counts_and_chunk_metric(self):
        conn=Mock()
        def stream(usage,timings):
            body=("data: "+json.dumps({"choices":[{"delta":{"content":"one"}}]})+"\n"+
                  "data: "+json.dumps({"choices":[{"delta":{"content":"two"}}],"usage":usage,"timings":timings})+"\n"+"data: [DONE]\n").encode()
            obj=BytesIO(body);obj.status=200;return obj
        status=BytesIO(b"{}");status.status=200
        conn.getresponse.side_effect=[stream({"prompt_tokens":8,"completion_tokens":2},{"cached_tokens":0}),
                                      stream({"prompt_tokens":4,"completion_tokens":2},{"cached_tokens":9}),status]
        with patch.object(bench.http.client,"HTTPConnection",return_value=conn):
            report=bench.run_serve_prefix_bench("http://127.0.0.1:8000",turns=["a","b"])
        self.assertFalse(report["prefix_reuse_verified"])
        self.assertIsNone(report["turns"][1]["cached_tokens"])
        self.assertEqual(report["itl_scope"],"sse_content_chunk_interarrival_not_token_latency")
        second=conn.request.call_args_list[1].kwargs["body"]
        self.assertEqual(json.loads(second)["messages"],[{"role":"user","content":"a"},{"role":"assistant","content":"onetwo"},{"role":"user","content":"b"}])

    def test_invalid_utf8_is_not_a_successful_generated_reply(self):
        with self.assertRaises((UnicodeDecodeError,ValueError,RuntimeError)):
            self.run_stream(b'data:{"choices":[{"delta":{"content":"\xff"}}]}\n\ndata:[DONE]\n')

    def test_quality_chat_index_scans_input_once_and_rejects_ambiguous(self):
        class CountingList(list):
            scans=0
            def __iter__(self):
                self.scans+=1;return super().__iter__()
        with tempfile.TemporaryDirectory() as d:
            root=pathlib.Path(d);runner=root/"runner";runner.touch();runner.chmod(0o755);(root/"stub.hsaco").touch()
            chat=CountingList([{"run":f"chat-tree-{i}","prompt":f"prompt_{i}"} for i in range(1000)])
            data={"chat":chat,"quality":[{"case":str(i),"forced":[1]*16} for i in range(100)]}
            cases=bench.prepare_kl_cases(root,root/"unused",data=data,vocab_size=4)
            self.assertEqual(len(cases),100);self.assertEqual(chat.scans,1)
            chat.append({"run":"chat-tree-0","prompt":"duplicate"})
            with self.assertRaisesRegex(ValueError,"duplicate KL case"):
                bench.prepare_kl_cases(root,root/"unused",data=data,vocab_size=4)


class BenchmarkCommandTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = pathlib.Path(temporary.name)
        model = self.root / "model.gguf"
        draft = self.root / "draft.gguf"
        model.write_text("test model")
        draft.write_text("test draft")
        core = self.root / "test-runner"
        core.write_text(
            f"#!{sys.executable}\n"
            "import json, pathlib, sys\n"
            "if '--gpu2-no-graph' in sys.argv: pathlib.Path(__file__).with_suffix('.direct').touch()\n"
            "if '--gpu2' in sys.argv:\n"
            "    print('[HETERO 2GPU] Primary=RX | FFN split: I_amd=14336 / I_nv=5632 (28%, 22/78 blks) | verify_d2h=fp32')\n"
            "print('[KFD NATIVE] 0 HIP / 0 ROCr | load+repack+IB=2.125s | weights=123 MiB')\n"
            "out = 'ALPHA-7392-MIYAZAKI DELTA-4819-RDNA3 OMEGA-9054-GLIMMER\\r\\n日本語\\r'\n"
            "if '--batch-jsonl' in sys.argv:\n"
            "    if '--fit-batch-kv' in sys.argv: print('[KFD BATCH KV] live_rows=133 fp16_rows=144')\n"
            "    src = pathlib.Path(sys.argv[sys.argv.index('--batch-jsonl') + 1])\n"
            "    dst = pathlib.Path(sys.argv[sys.argv.index('--batch-out') + 1])\n"
            "    dst.write_text('\\n'.join(json.dumps({'id': (case:=json.loads(line))['id'], 'finish_reason': ('stop' if case['chat'] else 'length'), 'prefill_tok': 5, 'prefill_ms': 1, 'prefill_tok_s': 5000, 'decode_tok': (4 if case['chat'] else case['max_tokens']-1), 'decode_ms': 2, 'decode_tok_s': 2000, 'output_text': ('wrap-answer' if json.loads(line)['id']=='swa_wrap_2132' else out)})\n"
            "                             for line in src.read_text().splitlines()))\n"
            "else:\n"
            "    print('  Prefill: 5 tok in 1 ms (5000 tok/s)')\n"
            "    n=4 if '--chat' in sys.argv else int(sys.argv[sys.argv.index('--max-tokens')+1])-1\n"
            "    print(f'  Decode : {n} tok in 2 ms (2000 tok/s, 0.5 ms/tok)')\n"
            "    if '--chat' in sys.argv: print('  Finish : stop')\n"
            "    print('Output: ' + ('wrap-answer' if 'The passphrase is' in sys.argv[sys.argv.index('--prompt')+1] else out))\n"
        )
        core.chmod(0o755)
        self.depth = self.root / "depth.json"
        self.depth.write_text(json.dumps({
            "depth": [{"prompt": f"prompt {i}"} for i in range(13)],
            "chat": [{"run": f"chat-tree-{i}", "prompt": f"chat {i}"} for i in range(6)],
        }))
        (self.root/"test.hsaco").write_bytes(b"fixture")
        self.argv = [
            "kfd_unified_bench.py", "--hsaco-dir", str(self.root), "--binary", str(core), "--no-sha-cache", "--model", str(model),
            "--draft-model", str(draft), "--depth-json", str(self.depth), "--card", "card1",
        ]
        self.peak = 15000 * 1024**2

    def run_benchmark(self, output, *options):
        stdout, stderr = StringIO(), StringIO()
        with (
            patch.object(sys, "argv", [*self.argv, "--output", str(output), *options]),
            patch.object(bench, "resolve_card", return_value="card1"),
            patch.object(bench, "read_drm_bytes", return_value=self.peak),
            patch.object(bench, "read_pswp", return_value={"pswpin": 0, "pswpout": 0}),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            try:
                rc = bench.main()
            except SystemExit as exc:
                rc = exc.code
        return rc, stdout.getvalue(), stderr.getvalue()

    def test_output_cannot_alias_artifact_or_reference(self):
        base=self.make_baseline()
        orig=base.read_bytes()
        target=self.root/"same-inode.json"
        target.hardlink_to(base)
        for path in [base,target,self.root/"model.gguf"]:
            with self.subTest(path=path),patch.object(bench,"run_with_telemetry",side_effect=AssertionError("no launch")):
                rc,_,why=self.run_benchmark(path,"--baseline-json",str(base))
                self.assertEqual(rc,2)
                self.assertIn("aliases",why)
                self.assertEqual(base.read_bytes(),orig)

    def test_unordered_completed_batch_remains_inspectable_but_not_ranked(self):
        core=self.root/"test-runner"
        core.write_text(core.read_text().replace("for line in src.read_text().splitlines()","for line in reversed(src.read_text().splitlines())"))
        target=self.root/"shuffled.json"
        rc,_,_=self.run_benchmark(target)
        self.assertEqual(rc,1)
        doc=json.loads(target.read_text())
        self.assertTrue(doc["partial"])
        self.assertFalse(doc["release_gate_eligible"])
        self.assertEqual([r["id"] for r in doc["observed_cases"]],doc["expected_case_ids"][::-1])

    def test_new_quant_names_record_digest_and_historical_pin_is_explicit(self):
        target=self.root/"Next-Nano-IQ3_S.gguf";target.write_bytes(b"new weights")
        draft=self.root/"Next-Nano-INT4-Q4_K.gguf";draft.write_bytes(b"new draft")
        self.argv[self.argv.index("--model")+1]=str(target)
        self.argv[self.argv.index("--draft-model")+1]=str(draft)
        output=self.root/"new-quant.json"
        rc,_,err=self.run_benchmark(output)
        self.assertEqual(rc,0,err)
        doc=json.loads(output.read_text())
        self.assertEqual(doc["hashes"]["model"],bench.hashlib.sha256(b"new weights").hexdigest())
        with patch.object(bench,"run_with_telemetry",side_effect=AssertionError("must not launch")):
            rc,_,_=self.run_benchmark(output,"--expected-model-sha256","pinned")
        self.assertNotEqual(rc,0)

    def test_complete_split_models_and_changed_draft_shard(self):
        target=[self.root/f"base-{i:05d}-of-00002.gguf" for i in (1,2)]
        draft=[self.root/f"draft-{i:05d}-of-00002.gguf" for i in (1,2)]
        for i,p in enumerate([*target,*draft]): p.write_bytes(bytes([i])*32)
        self.argv[self.argv.index("--model")+1]=str(target[0])
        self.argv[self.argv.index("--draft-model")+1]=str(draft[0])
        a,b=self.root/"base.json",self.root/"candidate.json"
        rc,_,err=self.run_benchmark(a)
        self.assertEqual(rc,0,err)
        doc=json.loads(a.read_text())
        self.assertEqual(len(doc["artifact_manifests"]["model"]),2)
        self.assertEqual(len(doc["artifact_manifests"]["draft_model"]),2)
        self.assertEqual(doc["artifact_digest_schema"]["model"],"strata-gguf-shards-v1")
        draft[1].write_bytes(b"replaced")
        with patch.object(bench,"run_with_telemetry",side_effect=AssertionError("must not launch")):
            rc,_,err=self.run_benchmark(b,"--baseline-json",str(a))
        self.assertEqual(rc,2)
        self.assertIn("Baseline draft_model SHA-256 differs",err)
        draft[1].unlink()
        with patch.object(bench,"run_with_telemetry",side_effect=AssertionError("must not launch")):
            rc,_,err=self.run_benchmark(b)
        self.assertEqual(rc,2)

    def test_screen_rejects_changed_hsaco_before_model_load(self):
        a,b=self.root/"base.json",self.root/"candidate.json"
        rc,_,err=self.run_benchmark(a,"--screen")
        self.assertEqual(rc,0,err)
        (self.root/"new.hsaco").write_bytes(b"changed")
        with patch.object(bench,"run_with_telemetry",side_effect=AssertionError("must not launch")):
            rc,_,err=self.run_benchmark(b,"--screen","--baseline-json",str(a))
        self.assertEqual(rc,2)
        self.assertIn("baseline binary, HSACO set",err)

    def test_multi_observation_baseline_missing_opportunity_does_not_fail_other_flags(self):
        sorted_name="STRATA_GLIMMER_DF2_SORTED_MERGE"
        pf_name="STRATA_KFD_PF_CU_TAIL"
        names=sorted_name+","+pf_name
        exe=self.root/"test-runner"
        source=exe.read_text().replace("'decode_tok': (4","'rounds': 2, 'decode_tok': (4")
        exe.write_text(source+f"\nimport os\nassert os.getenv('STRATA_BENCH_FLAG_RECEIPT')=='all'\n"
                       f"v=14 if os.getenv({sorted_name!r})=='1' else 0\n"
                       f"print('[STRATA FLAG] {sorted_name} selected='+str(v)+' neural=14')\n")
        a,b=self.root/"base-multi.json",self.root/"cand-multi.json"
        with patch.dict(bench.os.environ,{sorted_name:"0",pf_name:"0"}):
            rc,_,err=self.run_benchmark(a,"--screen","--observe-flags",names)
            self.assertEqual(rc,0,err)
            doc=json.loads(a.read_text())
            self.assertIsNone(doc["active_trial"])
            self.assertFalse(doc["flag_trials"][pf_name]["observed_processes"])
            self.assertNotIn("flag_adoption_ok",doc["gates"])
        with patch.dict(bench.os.environ,{sorted_name:"1",pf_name:"0"}):
            rc,_,err=self.run_benchmark(b,"--screen","--observe-flags",names,"--baseline-json",str(a))
            self.assertEqual(rc,0,err)
            doc=json.loads(b.read_text())
            self.assertEqual(doc["active_trial"],sorted_name)
            self.assertTrue(doc["gates"]["flag_adoption_ok"])
        with patch.dict(bench.os.environ,{sorted_name:"1",pf_name:"1"}), \
             patch.object(bench,"run_with_telemetry",side_effect=AssertionError("multiple ONs must not launch")):
            rc,_,err=self.run_benchmark(b,"--screen","--observe-flags",names)
            self.assertEqual(rc,2)
            self.assertIn("at most one",err)

    def test_observe_sorted_flag_records_completed_receipt_not_env_alone(self):
        name="STRATA_GLIMMER_DF2_SORTED_MERGE"
        exe=self.root/"test-runner"
        src=exe.read_text().replace("'decode_tok': (4","'rounds': 2, 'decode_tok': (4")
        exe.write_text(src+f"\nimport os\nassert os.getenv('STRATA_BENCH_FLAG_RECEIPT')=={name!r}\n"
                       f"if os.getenv({name!r})=='1': print('[STRATA FLAG] {name} selected=26 neural=26')\n")
        with patch.dict(bench.os.environ,{name:"1"}):
            dst=self.root/"observed.json"
            rc,_,error=self.run_benchmark(dst,"--observe-flag",name)
            self.assertEqual(rc,0,error)
            self.assertEqual(json.loads(dst.read_text())["flag_trial"]["observed_processes"]["batch"]["selected"],26)
            exe.write_text(src)
            rc,_,error=self.run_benchmark(dst,"--observe-flag",name)
            self.assertEqual(rc,1,error)
            self.assertFalse(json.loads(dst.read_text())["gates"]["flag_adoption_ok"])
        with patch.object(bench,"run_with_telemetry",side_effect=AssertionError("unsupported flag must stop before launch")):
            rc,_,error=self.run_benchmark(dst,"--observe-flag","STRATA_CUDA_SM86_CP_ASYNC_MT1")
            self.assertEqual(rc,2)
            self.assertIn("requires CUDA placement",error)

    def test_explicit_long_prompt_is_a_new_case_and_workload_identity(self):
        f=self.root/"long.txt"
        f.write_text("one long prompt "*200)
        dst=self.root/"long-result.json"
        rc,_,err=self.run_benchmark(dst,"--screen","--long-prompt-file",str(f),"--long-max-new","512")
        self.assertEqual(rc,0,err)
        doc=json.loads(dst.read_text())
        self.assertEqual(len(doc["fixed"]),3)
        self.assertEqual(doc["fixed"][-1]["id"],"long_0")
        f.write_text("changed long prompt "*200)
        with patch.object(bench,"fingerprint_many",side_effect=AssertionError("reject changed workload before hash")):
            rc,_,err=self.run_benchmark(self.root/"bad-long.json","--screen","--long-prompt-file",str(f),
                                        "--long-max-new","512","--baseline-json",str(dst))
        self.assertNotEqual(rc,0)
        self.assertIn("workload differs",err)

    def test_short_screen_retains_needle_and_does_not_match_full_baseline(self):
        quick = self.root/"short.json"
        rc, _, error = self.run_benchmark(quick, "--screen")
        self.assertEqual(rc, 0, error)
        data = json.loads(quick.read_text())
        self.assertEqual(data["scope"], "short-placement-screen")
        self.assertFalse(data["release_gate_eligible"])
        self.assertEqual(tuple(len(data[s]) for s in ("fixed","chat","needle")), (2,2,3))
        full = self.make_baseline()
        with patch.object(bench,"fingerprint_many",side_effect=AssertionError("must reject workload before reading weights")):
            rc, _, error = self.run_benchmark(self.root/"bad.json", "--screen", "--baseline-json", str(full))
        self.assertNotEqual(rc, 0)
        self.assertIn("workload differs", error)

    def make_baseline(self):
        base = self.root / "base.json"
        self.assertEqual(self.run_benchmark(base)[0], 0)
        return base

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'optional KL probe needs NumPy')
    def test_model_and_runtime_options_reach_both_kl_processes(self):
        self.peak = 13000 * 1024**2
        probe = self.root / "probe"
        probe.mkdir()
        (probe / "probe.hsaco").touch()
        runner = probe / "runner"
        runner.write_text(
            f"#!{sys.executable}\n"
            "import json, os, pathlib, struct, sys\n"
            "with pathlib.Path(__file__).with_name('observed').open('a') as f: "
            " print(json.dumps([sys.argv[1:], os.environ.get('FULL_HEAD'), "
            "os.environ.get('STRATA_VRAM_CAP_MIB')]), file=f)\n"
            "assert len(sys.stdin.buffer.read()) == 64\n"
            "sys.stderr.buffer.write(struct.pack('<3f', 3, 2, 1) * 17)\n"
        )
        runner.chmod(0o755)
        conf = json.loads(self.depth.read_text())
        conf['quality'] = [{'case': '0', 'forced': [1] * 16}]
        self.depth.write_text(json.dumps(conf))
        target = self.root / "probe-report.json"
        with patch.object(bench, 'VOCAB_SIZE', 3):
            rc, _, error = self.run_benchmark(target, '--ctx', '8192', '--shortlist', '48',
                                               '--max-vram-mib', '14000', '--probe-dir', str(probe))
        self.assertEqual(rc, 0, error)
        report=json.loads(target.read_text())
        self.assertTrue(report['gates']['kl_ok'])
        self.assertEqual(set(report["quality_probe"]["hsaco"]),{"probe.hsaco"})
        self.assertEqual(len(report["quality_probe"]["workload_sha256"]),64)
        self.assertEqual(report["quality_probe"]["case_count"],1)
        ref, cand = [json.loads(line) for line in (probe / 'observed').read_text().splitlines()]
        for args, _, cap in [ref, cand]:
            for flag, expected in [('--model', str(self.root / 'model.gguf')),
                                   ('--dflash2-model', str(self.root / 'draft.gguf')),
                                   ('--ctx', '8192'), ('--df2-shortlist', '48')]:
                self.assertIn(flag, args)
                self.assertEqual(args[args.index(flag) + 1], expected)
            self.assertEqual(cap, '14000')
        self.assertEqual((ref[1], cand[1]), ('1', None))

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'optional KL probe needs NumPy')
    def test_probe_vocab_geometry_is_explicit_and_recorded(self):
        probe=self.root/"probe";probe.mkdir()
        (probe/"test.hsaco").touch()
        runner=probe/"runner"
        runner.write_text(f"#!{sys.executable}\nimport sys,struct\n"
                          "assert len(sys.stdin.buffer.read())==64\n"
                          "sys.stderr.buffer.write(struct.pack('<5f',5,4,3,2,1)*17)\n")
        runner.chmod(0o755)
        conf=json.loads(self.depth.read_text());conf["quality"]=[{"case":"0","forced":[4]*16}]
        self.depth.write_text(json.dumps(conf))
        dst=self.root/"geometry.json"
        rc,_,err=self.run_benchmark(dst,"--probe-dir",str(probe),"--probe-vocab-size","5")
        self.assertEqual(rc,0,err)
        doc=json.loads(dst.read_text())
        self.assertTrue(doc["gates"]["kl_ok"])
        self.assertEqual(doc["quality_probe"]["vocab_size"],5)
        self.assertEqual(doc["kl_probe"][0]["argmax_match"],17)
        with patch.object(bench,"run_with_telemetry",side_effect=AssertionError("must not launch")):
            rc,_,_=self.run_benchmark(dst,"--probe-dir",str(probe),"--probe-vocab-size","4")
        self.assertEqual(rc,2)

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'optional KL probe needs NumPy')
    def test_probe_stops_on_changed_code_object_and_preserves_failure(self):
        probe=self.root/"probe";probe.mkdir()
        hsaco=probe/"probe.hsaco";hsaco.touch()
        runner=probe/"runner"
        runner.write_text(f"#!{sys.executable}\n"
                          "import sys,struct,pathlib\n"
                          "pathlib.Path(__file__).with_name('probe.hsaco').write_bytes(b'changed')\n"
                          "sys.stderr.buffer.write(struct.pack('<3f',3,2,1)*17)\n")
        runner.chmod(0o755)
        conf=json.loads(self.depth.read_text()); conf["quality"]=[{"case":"0","forced":[1]*16}]
        self.depth.write_text(json.dumps(conf))
        with patch.object(bench,"VOCAB_SIZE",3):
            rc,_,err=self.run_benchmark(self.root/"changed.json","--probe-dir",str(probe))
        self.assertEqual(rc,1,err)
        report=json.loads((self.root/"changed.json").read_text())
        self.assertFalse(report["gates"]["artifact_set_stable"])
        self.assertFalse(report["gates"]["kl_ok"])
        self.assertEqual(report["kl_probe"][0]["case"],"0")

    def test_requested_probe_is_validated_before_any_model_launch(self):
        probe = self.root / "probe"
        probe.mkdir()
        (probe / "runner").touch(mode=0o755)
        (probe / "probe.hsaco").touch()
        conf = json.loads(self.depth.read_text())
        for quality, flags in [([], []), ([{'case':'0', 'forced':[0]*15}], []),
                               ([{'case':'0', 'forced':[-1]*16}], []),
                               ([{'case':'no-such-chat', 'forced':[0]*16}], []),
                               ([{'case':'0', 'forced':[0]*16}], ['--kl-tol','inf']),
                               ([{'case':'0', 'forced':[0]*16}], ['--dflash2','off'])]:
            conf['quality'] = quality
            self.depth.write_text(json.dumps(conf))
            target = self.root / 'bad-probe.json'
            with self.subTest(quality=quality, flags=flags), patch.object(bench, 'run_with_telemetry',
                    side_effect=AssertionError('main suite launched before probe preflight')):
                rc, _, _ = self.run_benchmark(target, '--probe-dir', str(probe), *flags)
                self.assertEqual(rc, 2)
                self.assertFalse(target.exists())

    def test_no_timing_evidence_cannot_pass_even_with_matching_text(self):
        core = self.root / 'test-runner'
        core.write_text(core.read_text().replace('prefill_ms', 'ignored_pf').replace('Prefill:', 'Ignored:'))
        for mode in ([], ['--isolated']):
            target = self.root / 'no-timing.json'
            rc, _, _ = self.run_benchmark(target, *mode)
            self.assertEqual(rc, 1)
            self.assertFalse(json.loads(target.read_text())['gates']['timings_ok'])

    def test_wrap_answer_and_actual_swa_crossing_are_both_required(self):
        core = self.root / 'test-runner'
        for answer, length, valid in [('STONE-40', 2132, False), ('STONE-4057', 2048, False),
                                     ('STONE-4057', 2132, True)]:
            original = core.read_text()
            modified = original.replace('wrap-answer', answer)
            modified = modified.replace("'prefill_tok': 5", "'prefill_tok': " + str(length))
            modified = modified.replace('Prefill: 5 tok', f'Prefill: {length} tok')
            core.write_text(modified)
            try:
                for mode in ([], ['--isolated']):
                    target = self.root / 'wrap.json'
                    rc, _, _ = self.run_benchmark(target, '--include-wrap', *mode)
                    self.assertEqual(rc, 0 if valid else 1)
                    self.assertIs(json.loads(target.read_text())['gates']['wrap_ok'], valid)
            finally:
                core.write_text(original)

    def test_identical_workload_matches_across_execution_modes_with_crlf_output(self):
        base = self.make_baseline()
        cand = self.root / "isolated.json"
        self.assertEqual(self.run_benchmark(cand, "--isolated", "--baseline-json", str(base))[0], 0)
        result = json.loads(cand.read_text())
        self.assertEqual(result["card"], "card1")
        self.assertTrue(result["gates"]["hash_parity_ok"])

    @patch.object(bench, "read_nv_telemetry", return_value=(3210.5, 100.0))
    def test_gpu2_direct_launch_ab(self, _nv):
        output = self.root / "direct.json"
        marker = self.root / "test-runner.direct"
        for flags in ([], ["--gpu2-no-graph"]):
            rc, _, _ = self.run_benchmark(output, "--gpu2", "cuda", *flags)
            self.assertEqual(rc, 0)
            self.assertEqual(marker.exists(), bool(flags))
            self.assertEqual(json.loads(output.read_text())["gpu2_graph_disabled"], bool(flags))

    @patch.object(bench, "read_nv_telemetry", return_value=(3210.5, 100.0))
    def test_records_auto_gpu2_plan_per_process(self, _nv):
        for flags, count in [([], 1), (["--isolated"], 13)]:
            output = self.root / "report.json"
            rc, _, _ = self.run_benchmark(output, "--gpu2", "auto", "--gpu2-fp32-d2h", *flags)
            self.assertEqual(rc, 0)
            plans = json.loads(output.read_text())["gpu2_plans"]
            self.assertEqual(len(plans), count)
            self.assertEqual(set(plans.values()), {"cuda 22/78 FP32"})

    def test_records_one_startup_sample_per_process(self):
        batch = json.loads(self.make_baseline().read_text())
        self.assertEqual(batch.get("load_repack_ib_s"), {"batch": 2.125})
        output = self.root / "isolated.json"
        rc, summary, _ = self.run_benchmark(output, "--isolated")
        self.assertEqual(rc, 0)
        isolated = json.loads(output.read_text())
        ids = [f"r{i}" for i in range(4)] + [f"c{i}" for i in range(6)] + [f"needle_{i}" for i in range(3)]
        self.assertEqual(isolated.get("load_repack_ib_s"), dict.fromkeys(ids, 2.125))
        self.assertEqual(json.loads(summary).get("load_repack_ib_s"), isolated["load_repack_ib_s"])

    def test_strict_baseline_fails_when_same_case_id_uses_a_different_prompt(self):
        base = self.make_baseline()
        fixture = json.loads(self.depth.read_text())
        fixture["depth"][0]["prompt"] = "a different prompt that the fake engine answers identically"
        self.depth.write_text(json.dumps(fixture))
        cand = self.root / "different.json"
        rc, _, stderr = self.run_benchmark(cand, "--baseline-json", str(base))
        self.assertNotEqual(rc, 0)
        self.assertIn("workload", stderr)

    def test_strict_baseline_fails_when_draft_model_changes(self):
        base = self.make_baseline()
        (self.root / "draft.gguf").write_text("a different draft model")
        rc, _, stderr = self.run_benchmark(self.root / "different.json", "--baseline-json", str(base))
        self.assertNotEqual(rc, 0)
        self.assertIn("draft_model", stderr)

    def test_strict_baseline_fails_if_baseline_contains_extra_cases(self):
        base = self.make_baseline()
        baseline = json.loads(base.read_text())
        baseline["wrap"].append({"id": "extra", "output_sha256": "f" * 64})
        base.write_text(json.dumps(baseline))
        cand = self.root / "extra.json"
        self.assertEqual(self.run_benchmark(cand, "--baseline-json", str(base))[0], 1)
        self.assertEqual(json.loads(cand.read_text())["baseline_hash_mismatches"], ["extra"])

    def test_old_baseline_requires_regeneration(self):
        base = self.make_baseline()
        baseline = json.loads(base.read_text())
        baseline.pop("workload_sha256", None)
        base.write_text(json.dumps(baseline))
        rc, _, stderr = self.run_benchmark(self.root / "different.json", "--baseline-json", str(base))
        self.assertNotEqual(rc, 0)
        self.assertIn("regenerate", stderr.lower())

    def test_combined_serve_benchmark_fails_when_prefix_reuse_is_unverified(self):
        cand = self.root / "serve.json"
        serve_result = {
            "cold_turn1_ttft_ms": 1.0,
            "warm_mean_ttft_ms": 1.0,
            "ttft_speedup_x": 1.0,
            "prefix_reuse_verified": False,
        }
        with patch.object(bench, "run_serve_prefix_bench", return_value=serve_result):
            self.assertEqual(self.run_benchmark(cand, "--serve-bench", "--serve-url", "http://localhost")[0], 1)
        self.assertFalse(json.loads(cand.read_text())["gates"]["prefix_reuse_ok"])

    def test_fit_batch_reports_confirmed_reservation_and_rejects_incompatible_modes(self):
        dest = self.root / "fit.json"
        with patch.object(bench, "run_with_telemetry", wraps=bench.run_with_telemetry) as run:
            rc, _, error = self.run_benchmark(dest, "--ctx", "262144", "--fit-batch-kv")
        self.assertEqual(rc, 0, error)
        self.assertIn("--fit-batch-kv", run.call_args.args[0])
        result = json.loads(dest.read_text())
        self.assertEqual(result["ctx"], 262144)
        self.assertEqual(result["batch_kv"], {"live_rows": 133, "fp16_rows": 144})
        self.assertIn("144", bench.compare_ab_reports(result, result)["base_label"])
        for flag in ("--isolated", "--serve-bench", "--kv-2bit"):
            with self.subTest(flag=flag):
                self.assertEqual(self.run_benchmark(dest, "--fit-batch-kv", flag)[0], 2)

    def test_fit_batch_refuses_silent_fallback_and_wrong_bounds(self):
        for log in ("", "[KFD BATCH KV] live_rows=132 fp16_rows=144",
                    "[KFD BATCH KV] live_rows=133 fp16_rows=262144"):
            with self.subTest(log=log), self.assertRaises(ValueError):
                bench.confirm_batch_kv(log, [{"id": "a", "max_tokens": 129}],
                                       {"a": {"prefill_tok": 5}}, "tree", 262144)
        self.assertEqual(bench.confirm_batch_kv(
            "[KFD BATCH KV] live_rows=148 fp16_rows=149", [{"id": "a", "max_tokens": 129}],
            {"a": {"prefill_tok": 5}}, "on", 149)["fp16_rows"], 149)

    def test_single_wmma_tail_flag_reaches_child_and_report(self):
        base = self.make_baseline()
        dest = self.root / "wmma.json"
        with patch.object(bench, "run_with_telemetry", wraps=bench.run_with_telemetry) as run:
            rc, _, err = self.run_benchmark(dest, "--wmma-tail", "--baseline-json", str(base))
        self.assertEqual(rc, 0, err)
        self.assertIn("--wmma-tail", run.call_args.args[0])
        report = json.loads(dest.read_text())
        self.assertTrue(report["wmma_tail"])
        self.assertTrue(report["gates"]["hash_parity_ok"])
        for flags in (["--gpu2", "auto"], ["--kv-2bit"], ["--dflash2", "tree32"], ["--variant", "prefill32"]):
            with self.subTest(flags=flags):
                self.assertEqual(self.run_benchmark(dest, "--wmma-tail", *flags)[0], 2)

    def test_profile_and_cli_limits_reach_both_child_and_report(self):
        dest = self.root / "limits.json"
        for cli, manual, expected in [(15872, 14999, 14999), (14999, 15872, 14999), (15872, 15872, 15360)]:
            env = {"STRATA_OS_PROFILE": "linux_rocm_display", "STRATA_HIP_SAFE_CAP_MIB": str(manual)}
            with self.subTest(env=env, cli=cli), patch.dict(bench.os.environ, env, clear=True), patch.object(
                bench, "run_with_telemetry", wraps=bench.run_with_telemetry
            ) as run:
                rc, _, stderr = self.run_benchmark(dest, "--max-vram-mib", str(cli))
                ok = expected >= 15000
                self.assertEqual(rc, 0 if ok else 1, stderr)
                self.assertEqual(run.call_args.kwargs["env"]["STRATA_HIP_SAFE_CAP_MIB"], str(expected))
                doc = json.loads(dest.read_text())
                self.assertEqual(doc["max_vram_mib"], expected)
                self.assertIs(doc["gates"]["vram_ok"], ok)

    def test_only_selected_card_connectors_limit_headless_budget(self):
        for card, status in (("card0", "connected"), ("card1", "disconnected")):
            d = self.root / (card + "-DP-1")
            d.mkdir()
            (d / "status").write_text(status)
        writeback = self.root / "card1-Writeback-1"
        writeback.mkdir()
        (writeback / "status").write_text("unknown")
        self.assertEqual(bench.resolve_vram_cap("card1", {}, 15872, self.root), 15872)
        self.assertEqual(bench.resolve_vram_cap("card0", {}, 15872, self.root), 15360)
        (self.root / "card1-DP-1/status").write_text("unknown")
        self.assertEqual(bench.resolve_vram_cap("card1", {}, 15872, self.root), 15360)
        for bad in ("0", "15873", "NaN", "15000.5", "-1", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench.resolve_vram_cap("card1", {"STRATA_HIP_SAFE_CAP_MIB": bad}, 15872, self.root)

    def test_both_execution_modes_report_missing_vram(self):
        self.peak = 0
        for options in ([], ["--isolated"]):
            with self.subTest(options=options):
                cand = self.root / "no-vram.json"
                self.assertEqual(self.run_benchmark(cand, *options)[0], 1)
                result = json.loads(cand.read_text())
                self.assertFalse(result["gates"]["vram_ok"])
                self.assertTrue(result["gates"]["swap_ok"])
                self.assertIsNone(result["fixed"][0]["peak_vram_mib"])


if __name__ == "__main__":
    unittest.main()
