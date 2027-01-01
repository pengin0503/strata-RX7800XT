"""Counterexamples from executable B1–B6 review: compare what actually ran."""
import hashlib
import json
import struct
import subprocess
import unittest
from unittest.mock import patch
from tests.test_kfd_placement_screen import report
from tools import kfd_unified_bench as bench

def arm(scale=1):
    r = report()
    rows = [row for suite in bench.RUN_SUITES for row in r[suite]]
    for row in rows:
        row.update(finish_reason="stop", decode_ms=50/scale)
    n = sum(row['decode_tok'] + 1 for row in rows)
    r['process_energy'] = bench.summarize_process_energy([dict(id="batch", output_tokens=n, gpu_energy_j_estimate=10*scale)])
    r['relay_receipts'] = dict(batch=dict(scope="batch", measurement="logical_completed_payload_not_physical_link",
                               output_tokens=n,completed_nv_h2d_bytes=n*100*scale,completed_nv_d2h_bytes=0))
    return r

class Evidence(unittest.TestCase):
    def test_all_workload_not_just_text_parity(self):
        for mutation in ['none','termination','missing','decode','reorder','identity']:
            with self.subTest(mutation=mutation):
                a,b=arm(),arm(2)
                if mutation=='termination': b['chat'][0]['finish_reason']='length'
                if mutation=='missing': b['chat'][0].pop('finish_reason')
                if mutation=='decode': b['chat'][0]['decode_tok']+=1
                if mutation=='reorder':
                    for rep in [a,b]:
                        rep['fixed'].append(dict(rep['fixed'][0], id='4'))
                        rep['process_energy']['processes'][0]['output_tokens']=20
                        rep['relay_receipts']['batch']['output_tokens']=20
                    b['fixed'].reverse()
                if mutation=='identity': b['workload_sha256']='f'*64
                diff=bench.compare_ab_reports(a,b)
                self.assertEqual(diff['hash_parity_ok'],mutation!='identity')
                self.assertEqual(bench.matched_placement_screen(a,b)['comparable'],mutation=='none')
                for k in ('process_gpu_j','logical_nv_h2d_bytes_per_output_token'):
                    self.assertEqual(diff[k]['delta_pct'],100 if mutation=='none' else None)
                if mutation!='none':
                    self.assertIsNone(diff['chat_decode_tok_s']['delta_pct'])
                self.assertEqual(diff['logical_nv_d2h_bytes_per_output_token']['base'],0.0)
                self.assertIsNone(diff['logical_nv_d2h_bytes_per_output_token']['delta_pct'])
    def test_local_rates_not_untrusted_aggregates(self):
        a,b=arm(),arm(2)
        b['fixed_aggregate']={'decode_summed_tok_s':8000}
        self.assertEqual(bench.compare_ab_reports(a,b)['fixed_decode_tok_s']['delta_pct'],100)
        b['fixed'][0]['decode_ms']=float('nan')
        d=bench.compare_ab_reports(a,b)
        self.assertIsNone(d['fixed_decode_tok_s']['delta_pct'])
        self.assertNotIn('nan',bench.format_ab_markdown(d).lower())
    def test_telemetry_columns_independent(self):
        for line, expected in [('3336, N/A',(3336.,None)),('3336, 0',(3336.,None)),
                               ('N/A, 80',(None,80.)),('0, 80',(0.,80.)),('3336, 80',(3336.,80.)),
                               ('nan, inf',None),('10, 20\n30, 40',None)]:
            with self.subTest(line=line), patch.object(bench.subprocess,'run',return_value=subprocess.CompletedProcess([],0,line,'')):
                self.assertEqual(bench.read_nv_telemetry(),expected)
    def test_prefill_first_id_and_true_end(self):
        raw=arm()['fixed'][0]|{'id':'a','output_text':'x','decode_tok':3}
        exp={'id':'a','max_tokens':5,'chat':False}
        for row in [dict(raw,id='b'), raw, dict(raw,decode_tok=5), dict(raw,decode_tok=True)]:
            with self.assertRaises(ValueError):
                bench.validate_case(exp,row)
        self.assertEqual(bench.validate_case(exp,dict(raw,finish_reason=None,decode_tok=4)),'length')
        self.assertEqual(bench.validate_case(dict(exp,chat=True),dict(raw,finish_reason='stop')),'stop')
        with self.assertRaises(ValueError):
            bench.validate_case(dict(exp,chat=True),dict(raw,finish_reason='length'))
    def test_full_ids_not_just_text_or_prefix(self):
        a,b=arm(),arm()
        def row(ids):
            native=dict(a['fixed'][0], decode_tok=len(ids)-1, output_text='same', generated_ids=ids)
            return bench.parse_batch_jsonl_records(json.dumps(native),peak={},max_vram_mib=1,expect_substr_by_id={})[0]
        x=list(range(26))
        for rep,ids in ((a,x),(b,x[:-1]+[4000000000])):
            for name in ('chat','needle'): rep[name]=[]
            rep['fixed']=[row(ids)]
        expected=hashlib.sha256(struct.pack('<26I',*x)).hexdigest()
        self.assertEqual(a['fixed'][0]['token_ids_sha256'],expected)
        d=bench.compare_ab_reports(a,b)
        self.assertTrue(d['hash_parity_ok'])
        self.assertFalse(d['token_ids_match'])
        self.assertIsNone(d['fixed_decode_tok_s']['delta_pct'])
        b['fixed'][0].pop('token_ids_sha256')
        self.assertIsNone(bench.compare_ab_reports(a,b)['token_ids_match'])

    def test_isolated_order_by_case_and_unknown_does_not_veto_independent_suite(self):
        a,b=arm(),arm()
        for rep in (a,b):
            rep["execution_mode"]="isolated"
            rep["fixed"].extend([dict(rep["fixed"][0],id="long_0"),dict(rep["fixed"][0],id="long_1")])
        b["fixed"].reverse()
        self.assertTrue(bench.matched_placement_screen(a,b)["comparable"])
        b["chat"][0].pop("finish_reason")
        d=bench.compare_ab_reports(a,b)
        self.assertEqual(d["fixed_decode_tok_s"]["delta_pct"],0)
        self.assertIsNone(d["chat_decode_tok_s"]["delta_pct"])

    def test_round_trace_reconciles_bin_crossing_stop_and_true_acceptance(self):
        def record(emitted,first,ordinary,forced,accepted,correction,rounds,proposed,verified,crossing,ms):
            return dict(emitted=emitted,first=first,ordinary=ordinary,forced=forced,accepted=accepted,
                        correction=correction,rounds=rounds,proposed=proposed,verified=verified,
                        crossing_rounds=crossing,round_wall_ms=ms)
        bins=[record(1024,1,1022,0,1,0,0,0,0,0,0.),record(4,0,0,1,2,1,1,15,16,1,0.03)]
        r=bench.round_bin_receipt(bins,1027,1)["round_trace"]
        self.assertEqual((r["emitted"],r["rounds"],r["accepted"],r["forced"],r["round_wall_ms"]),(1028,1,3,1,0.03))
        with self.assertRaises(ValueError): bench.round_bin_receipt(bins,1027,2)
        with self.assertRaises(ValueError): bench.round_bin_receipt(bins,1026,1)
        for n,forced in ((10,4),(6,0)):
            tr=bench.round_bin_receipt([record(n,1,0,forced,3,2,2,30,32,0,0.3)],n-1,2)["round_trace"]
            self.assertEqual(tr["target_emitted_per_round"],2.5)
            self.assertEqual(tr["accepted_proposals_per_round"],1.5)
        self.assertIsNone(bench.round_bin_receipt([record(1,1,0,0,0,0,0,0,0,0,0)],0,0)
                          ["round_trace"]["accepted_proposals_per_round"])

    def test_isolated_generated_output_cannot_inject_finish_or_ids(self):
        out=bench.parse_stats("  [KFD DFLASH2] rounds=17 (copy=1)\n  Decode : 2 tok in 2 ms (1000 tok/s)\n"
                              "[BENCH GENERATED IDS] [8,7,6]\n  Finish : stop\n  Output : z\n  Finish : length\n"
                              "[BENCH GENERATED IDS] [5,7,6]\n")
        self.assertEqual(out["finish_reason"],"stop")
        self.assertEqual(out["spec_rounds"],17)
        self.assertEqual(out["token_ids_count"],3)
        with self.assertRaises(ValueError):
            bench.token_receipt([1,2],2)
        for bad in [True,-1,1<<32]:
            with self.assertRaises(ValueError): bench.token_receipt([bad],0)

    def test_known_output_identity_and_text_comparison_are_distinct(self):
        a,b=arm(),arm()
        for rep in (a,b):
            for suite in bench.RUN_SUITES:
                for row in rep[suite]: row.update(bench.token_receipt(list(range(5)),4))
        self.assertTrue(bench.compare_ab_reports(a,b)["token_ids_match"])
        b["needle"][0]["token_ids_count"]=4
        self.assertIsNone(bench.compare_ab_reports(a,b)["token_ids_match"])

    def test_token_signature_uses_exact_wire_and_canonical_workload_json(self):
        suites={"chat":[{"id":"a","prompt":'日🚀\r\n"\\'*30000},{"prompt":"ラベル","id":"b"}]}
        answers={"b":"傘","a":"日"}
        legacy=json.dumps({"suites":suites,"needle_answers":answers},ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()
        self.assertEqual(bench.workload_digest(suites,answers),hashlib.sha256(legacy).hexdigest())

    def test_phase_receipts_are_ordered_and_disjoint_from_process_bytes(self):
        def log(stage,x):
            return (f"[KFD RELAY PHASE] phase={stage} jobs=2 ffn_nv_h2d={x} ffn_nv_d2h=32768 "
                    f"lm_nv_h2d=4 lm_nv_d2h=32 scope=completed_logical_bytes\n")
        a,b=arm(),arm()
        for rep,k in [(a,1),(b,2)]:
            rows=[row for s in bench.RUN_SUITES for row in rep[s]]
            self.assertTrue(bench.bind_relay_phases((log('prefill',1024*k)+log('decode',128))*len(rows),rows))
        d=bench.compare_ab_reports(a,b)
        self.assertEqual(d["logical_relay_bytes_per_phase_token"]["prefill"]["ffn_nv_h2d"]["delta_pct"],100)
        self.assertEqual(d["logical_relay_bytes_per_phase_token"]["decode"]["ffn_nv_h2d"]["delta_pct"],0)
        self.assertEqual(d["logical_nv_h2d_bytes_per_output_token"]["delta_pct"],0)
        for bad in [log('decode',4)+log('prefill',4),log('prefill',4),log('prefill',4)+log('decode',4)*2,
                    log('prefill',1<<64)+log('decode',8)]:
            row={}
            self.assertFalse(bench.bind_relay_phases(bad,[row]))
            self.assertNotIn("relay_phase_bytes",row)

    def test_full_length_explicit_workloads_are_not_capped_by_file_count_or_bytes(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from tools.kfd_quick_search import long_cases
        with TemporaryDirectory() as d:
            paths=[Path(d)/str(i) for i in range(5)]
            for i,path in enumerate(paths): path.write_bytes((b'x'*(4*1024*1024)+b'\r\n') if i==0 else str(i).encode())
            cases=long_cases(paths,1100000)
            self.assertEqual(len(cases),5)
            self.assertEqual(len(cases[0]['prompt']),4*1024*1024+2)
            self.assertTrue(cases[0]['prompt'].endswith('\r\n'))
