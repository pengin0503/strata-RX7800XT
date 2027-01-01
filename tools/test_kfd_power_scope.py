#!/usr/bin/env python3
"""KFD bench energy regressions (hardware-free).
Run: python3 -m unittest discover -s tools -p test_kfd_power_scope.py
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import kfd_unified_bench as m


class EnergyTest(unittest.TestCase):
    def test_decode_cannot_use_process_power(self):
        def row(ms, power):
            return m.parse_batch_jsonl_records(json.dumps({
                "id":"case", "output_text":"same", "decode_tok":100,
                "decode_ms":ms,
            }), peak={"vram_bytes":1000,"avg_total_gpu_power_w":power},
                max_vram_mib=15872,expect_substr_by_id={})[0]
        a,b=row(1000,65),row(1100,91.05)
        # Old formula ranks A=1.5385 > B=.9985; actual decode energy is B better.
        self.assertIsNone(a["decode_tok_per_joule"])
        self.assertIsNone(b["decode_tok_per_joule"])
        self.assertIsNone(m.aggregate_rates([a,b])["decode_tok_per_joule"])

    def test_missing_second_board_not_zero(self):
        with patch.object(m,"read_amd_power_w",return_value=100.0), \
             patch.object(m,"read_nv_telemetry",return_value=None), \
             patch.object(m,"read_drm_bytes",return_value=4096), \
             patch.object(m,"read_pswp",return_value={"pswpin":0,"pswpout":0}):
            _,_,peak=m.run_with_telemetry([sys.executable,"-c","import time; time.sleep(.35)"],
                env=os.environ.copy(),card="card0",sample_nv=True,poll_s=.01)
        self.assertIsNone(peak["avg_total_gpu_power_w"])
        self.assertIsNone(peak["process_gpu_energy_j_estimate"])
        self.assertAlmostEqual(peak["avg_amd_power_w"],100.0)

    def test_two_mock_boards_process_window(self):
        with patch.object(m,"read_amd_power_w",return_value=100.0), \
             patch.object(m,"read_nv_telemetry",return_value=(1500.0,50.0)), \
             patch.object(m,"read_drm_bytes",return_value=4096), \
             patch.object(m,"read_pswp",return_value={"pswpin":0,"pswpout":0}):
            _,_,peak=m.run_with_telemetry([sys.executable,"-c","import time; time.sleep(.35)"],
                env=os.environ.copy(),card="card0",sample_nv=True,poll_s=.01)
        self.assertAlmostEqual(peak["avg_total_gpu_power_w"],150.0)
        self.assertAlmostEqual(peak["process_gpu_energy_j_estimate"],150*peak["process_wall_s"])
        self.assertEqual(peak["nv_vram_mib"],1500.0)

    def test_reject_ambiguous_or_invalid_nv_samples(self):
        for result,expected in [("10, 50\n20, 70\n",None),("10, nan\n",(10.,None)),
                                ("10, 0\n",(10.,None)),("-1, 50\n",(None,50.))]:
            with patch.object(m.subprocess,"run",return_value=subprocess.CompletedProcess([],0,result,"")):
                self.assertEqual(m.read_nv_telemetry(),expected,result)

    def test_integrates_same_window(self):
        # A's decode runs 1s at 200W; B takes 1.1s at 140W.
        a=m.integrate_power_window([(0,200.),(.5,200.),(1,200.)],0,1)
        b=m.integrate_power_window([(0,140.),(.55,140.),(1.1,140.)],0,1.1)
        self.assertAlmostEqual(a,200)
        self.assertAlmostEqual(b,154)
        self.assertGreater(100/b,100/a)
        self.assertAlmostEqual(m.integrate_power_window([(0,100.),(.2,120.),(.9,190.),(1,200.)],.1,.8),101.5)

    def test_no_extrapolation_missing_or_gap(self):
        for samples in [[],[(.2,100.),(1,100.)],[(0,100.),(.5,None),(1,100.)],
                        [(0,100.),(1.1,100.)],[(0,100.),(.5,float("nan")),(1,100.)],
                        [(0,100.),(.5,100.),(.4,100.),(1,100.)]]:
            self.assertIsNone(m.integrate_power_window(samples,0,1))

    def test_sum_tokens_over_sum_energy_once(self):
        records=[{"output_tokens":100,"gpu_energy_j_estimate":200.0},
                 {"output_tokens":200,"gpu_energy_j_estimate":100.0}]
        self.assertAlmostEqual(m.summarize_process_energy(records)["output_tokens_per_gpu_joule_estimate"],1.0)
        records[1]["gpu_energy_j_estimate"]=None
        self.assertIsNone(m.summarize_process_energy(records)["output_tokens_per_gpu_joule_estimate"])

    def test_cli_counts_batch_or_isolated_energy_once(self):
        import contextlib, io, tempfile
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            (p/"model.gguf").write_bytes(b"fixture target")
            (p/"draft.gguf").write_bytes(b"fixture draft")
            (p/"runner").write_bytes(b"fixture runner")
            (p/"runner").chmod(0o755)
            (p/"hsaco").mkdir()
            # Actual benchmark requires an artifact manifest; fake execution
            # still supplies its explicit synthetic module identity.
            (p/"hsaco"/"synthetic.hsaco").write_bytes(b"hardware-free fixture")
            (p/"depth.json").write_text(json.dumps({"depth":[{"prompt":f"fixed {i}"} for i in range(16)],
                "chat":[{"run":f"chat-tree-{i}","prompt":f"chat {i}"} for i in range(6)],"quality":[]}))
            def answer(prompt):
                if prompt == m.WRAP_PROMPT: return m.WRAP_ANSWER
                for c in m.NEEDLE_CASES:
                    if isinstance(c,dict):
                        if c["prompt"]==prompt:return c["expected"]
                    elif c[1] in prompt:return c[1]
                return "fixture answer"
            peak={"vram_bytes":1024**2,"gtt_bytes":0,"rss_bytes":0,"nv_vram_mib":1,
                  "pswpin_delta":0,"pswpout_delta":0,"avg_total_gpu_power_w":150.0,
                  "process_wall_s":2.0,"process_amd_energy_j_estimate":100.,"process_nv_energy_j_estimate":200.,
                  "process_gpu_energy_j_estimate":300.,"nv_required":True}
            def fake(cmd,env,card,sample_nv):
                if "--batch-jsonl" in cmd:
                    cases=Path(cmd[cmd.index("--batch-jsonl")+1]).read_text().splitlines()
                    rows=[{"id":c["id"],"prefill_tok":2132,"prefill_ms":100.,"prefill_tok_s":21320.,"decode_tok":10 if c["chat"] else c["max_tokens"]-1,
                           "finish_reason":"stop" if c["chat"] else "length",
                           "decode_ms":100.,"decode_tok_s":100.,"output_text":answer(c["prompt"])}
                          for c in (json.loads(x) for x in cases)]
                    Path(cmd[cmd.index("--batch-out")+1]).write_text("\n".join(map(json.dumps,rows)))
                    return "", "", peak
                prompt=cmd[cmd.index("--prompt")+1]
                n=10 if "--chat" in cmd else int(cmd[cmd.index("--max-tokens")+1])-1
                return f"Prefill: 2132 tok in 100 ms (21320 tok/s)\nDecode : {n} tok in 100 ms (100 tok/s)\n"+("Finish : stop\n" if "--chat" in cmd else "")+"Output : "+answer(prompt)+"\n","",peak
            for isolated in (False,True):
                output=p/"result.json"
                argv=["test","--model",str(p/"model.gguf"),"--draft-model",str(p/"draft.gguf"),
                      "--expected-model-sha256","","--expected-draft-sha256","","--binary",str(p/"runner"),
                      "--hsaco-dir",str(p/"hsaco"),"--depth-json",str(p/"depth.json"),"--output",str(output),
                      "--no-sha-cache","--gpu2","cuda","--include-wrap"]+ (["--isolated"] if isolated else [])
                with patch.object(sys,"argv",argv),patch.object(m,"resolve_card",return_value="card0"), \
                      patch.object(m,"run_with_telemetry",side_effect=fake),contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(m.main(),0)
                report=json.loads(output.read_text())
                energy=report["process_energy"]
                self.assertEqual(len(energy["processes"]),14 if isolated else 1)
                self.assertEqual(energy["gpu_energy_j_estimate"],300*(14 if isolated else 1))
                self.assertEqual(energy["output_tokens"],len(report["fixed"])*129+(14-len(report["fixed"]))*11)  # first token comes from prefill
                self.assertEqual(energy["token_basis"], "all_generated_ids_including_first")
                self.assertIsNone(report["fixed_aggregate"]["decode_tok_per_joule"])

if __name__ == "__main__":
    unittest.main()

