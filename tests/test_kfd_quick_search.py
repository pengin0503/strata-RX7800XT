"""A short search never weakens a qualification report."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tools import kfd_unified_bench as kfd
from tools import kfd_quick_search as search


class QuickSearch(unittest.TestCase):
    def test_screen_keeps_extreme_lengths_and_all_needles(self):
        fixed=[dict(id=str(i),prompt="x"*n,max_tokens=129) for i,n in enumerate([10,50,3,12])]
        chat=[dict(id=str(i+4),prompt="y"*n,max_tokens=96) for i,n in enumerate([8,1,9,40,20,7])]
        suites=dict(fixed=fixed,chat=chat,needle=[dict(id=str(i)) for i in range(10,13)],wrap=[])
        out=search.screen_cases(suites)
        self.assertEqual([r["id"] for r in out["fixed"]],["1","2"])
        self.assertEqual([r["id"] for r in out["chat"]],["5","7"])
        self.assertEqual(out["needle"],suites["needle"])
        self.assertEqual(len(suites["fixed"]),4)
        self.assertEqual(len(out["chat"]),2)

    def test_long_inputs_do_not_displace_short_screen_or_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/"a",Path(d)/"b"
            a.write_text("日本語 " * 500);b.write_text("code " * 900)
            long=search.long_cases([a,b],2048)
            self.assertEqual([r["max_tokens"] for r in long],[2048,2048])
            suites={"fixed":[dict(id=str(i),prompt="x"*n) for i,n in enumerate([10,50,3,12])]+long,
                    "chat":[],"needle":[],"wrap":[]}
            selected=search.screen_cases(suites)
            self.assertEqual([r["id"] for r in selected["fixed"]],["1","2","long_0","long_1"])
            with self.assertRaises(ValueError): search.long_cases([a,a],2048)
            b.write_bytes(b"bad\x00")
            with self.assertRaises(ValueError): search.long_cases([b],2048)

    def test_rank_long_and_original_short_independently(self):
        from tests.test_kfd_placement_screen import report
        a,b=report(),report()
        a["fixed"].append(dict(a["fixed"][0],id="long_0",prefill_tok=4096,prefill_ms=1000))
        b["fixed"].append(dict(a["fixed"][1],prefill_ms=500))
        b["fixed"][0]["prefill_ms"]*=2
        comp=kfd.matched_placement_screen(a,b)
        self.assertTrue(comp["comparable"])
        self.assertEqual(comp["rates"]["short_fixed"]["prefill"]["candidate_over_baseline"],0.5)
        self.assertEqual(comp["long_case_rates"]["long_0"]["prefill"]["candidate_over_baseline"],2.)
        self.assertEqual(search.vector(a,b,kfd.matched_placement_screen)[0],0.5)
        self.assertEqual(search.vector(a,b,kfd.matched_placement_screen)[4],2.)
        b["fixed"][1]["decode_tok"]=0
        self.assertFalse(kfd.matched_placement_screen(a,b)["comparable"])

    def test_only_explicit_split_candidates_and_no_identical_trials(self):
        self.assertEqual(search.splits("auto,22,off"),["auto","22","off"])
        for bad in ("", "off,off", "0", "-1", "02", "auto,2,2","--gpu2"):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                search.splits(bad)

    def test_pareto_keeps_prefill_decode_tradeoffs_and_no_fake_winner(self):
        result=search.pareto([("A",[2,1,2,1]),("B",[1,2,1,2]),("C",[0.9,0.9,0.9,0.9]),
                              ("D",[2,1,2,1])])
        self.assertEqual(result,["A","B","D"])

    def test_search_uses_one_load_per_arm_and_reverses_order(self):
        def compare(a,b):
            ratio=b["speed"]/a["speed"]
            return {"comparable": True, "rates": {s:{k:{"candidate_over_baseline":ratio}
                    for k in ("prefill","decode")} for s in ("fixed","chat")}}
        def launch(cmd, timeout):
            log.append(cmd)
            path=Path(cmd[cmd.index("--output")+1])
            gpu2=cmd[cmd.index("--gpu2")+1]
            split=22 if gpu2!="off" else 0
            row=dict(scope="short-placement-screen", speed=2 if split else 1,gpu2=gpu2,
                     ffn_split_nv=split, gpu2_plans={"batch":"cuda 22/78 FP16"})
            path.write_text(json.dumps(row))
            return 0
        with tempfile.TemporaryDirectory() as d:
            log=[]
            out=Path(d)/"run"
            self.assertEqual(search.run_search(["bench"],out,["off","22"],2,10,compare,launch),0)
            doc=json.loads((out/"summary.json").read_text())
            self.assertEqual([r["split"] for r in doc["trials"]],["off","22","22","off"])
            self.assertEqual(doc["pareto"],["22"])
            self.assertEqual(doc["ratios"]["22"]["minima"],[2,2,2,2])
            self.assertFalse(doc["release_gate_eligible"])
            self.assertEqual(len(log),4)

    def test_nonzero_arm_stops_search_and_preserves_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"run"
            log=[]
            def fail(cmd, timeout):
                log.append(cmd)
                return 1
            self.assertEqual(search.run_search(["bench"],out,["off","auto","22"],2,10,None,fail),1)
            self.assertEqual(len(log),1)
            doc=json.loads((out/"summary.json").read_text())
            self.assertFalse(doc["complete"])
            self.assertEqual(doc["trials"][0]["split"],"off")

    def test_campaign_stops_on_artifact_or_hsaco_membership_change(self):
        import os
        for kind in ("binary", "hsaco"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as d:
                root=Path(d)
                exe=root/"bin"; exe.write_bytes(b"abcd")
                hsaco=root/"hsaco"; hsaco.mkdir(); (hsaco/"a.hsaco").touch()
                calls=[]
                def launch(cmd, timeout):
                    calls.append(cmd)
                    if kind=="binary":
                        st=exe.stat(); exe.write_bytes(b"efgh")
                        os.utime(exe,ns=(st.st_atime_ns,st.st_mtime_ns))
                    else:
                        (hsaco/"new.hsaco").touch()
                    return 0
                with patch.object(kfd,"read_pswp",return_value={"pswpin":0,"pswpout":0}), \
                     patch.object(kfd.placement,"zero_swap_used",return_value=True):
                    rc=search.run_search(["bench","--binary",str(exe),"--hsaco-dir",str(hsaco)],
                                         root/"out",["off","auto"],2,10,None,launch)
                self.assertEqual(rc,1)
                self.assertEqual(len(calls),1)
                self.assertIn("artifact",json.loads((root/"out"/"summary.json").read_text())["failure"])

    def test_malformed_rate_vector_rejected_before_next_arm(self):
        bad={"comparable":True,"rates":{s:{k:{"candidate_over_baseline":10**400} for k in ("prefill","decode")} for s in ("fixed","chat")}}
        self.assertIsNone(search.vector({}, {}, lambda a,b:bad))

    def test_incomplete_or_nonfinite_report_never_ranked(self):
        baseline={"id":"baseline"}
        yes={"comparable":True,"rates":{s:{k:{"candidate_over_baseline":2} for k in ("prefill","decode")} for s in ("fixed","chat")}}
        for report in ({"comparable":False,"rates":None}, {"comparable":True,"rates":{}},
                       {"comparable":True,"rates":{s:{k:{"candidate_over_baseline":float("nan")} for k in ("prefill","decode")} for s in ("fixed","chat")}}):
            with patch.object(kfd,"matched_placement_screen",return_value=report):
                self.assertIsNone(search.vector(baseline,baseline,kfd.matched_placement_screen))
        self.assertEqual(search.vector(baseline,baseline,lambda a,b:yes),[2,2,2,2])

class BoardTime(unittest.TestCase):
    @staticmethod
    def compare(a,b):
        vals=[v/w for v,w in zip(b["speed"],a["speed"])]
        return {"comparable":True,"rates":{
            s:{stage:{"candidate_over_baseline":vals[i*2+j]}
               for j,stage in enumerate(("prefill","decode"))}
            for i,s in enumerate(("fixed","chat"))}}

    def test_adaptive_whole_rounds_save_loads_without_losing_tradeoffs(self):
        speeds={"off":[1]*4,"22":[1.3]*4,"24":[0.8]*4,"26":[1.4,0.9,1.4,0.9]}
        calls=[]
        def launch(cmd, timeout):
            name=cmd[cmd.index("--gpu2")+1]
            if name=="cuda":name=cmd[cmd.index("--ffn-split-nv")+1]
            calls.append(name)
            path=Path(cmd[cmd.index("--output")+1])
            path.write_text(json.dumps(dict(scope="short-placement-screen",speed=speeds[name],
                gpu2="off" if name=="off" else "cuda",ffn_split_nv=0 if name=="off" else int(name),
                gpu2_plans={"batch":f"cuda {name}/78 FP16"})))
            return 0
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"run"
            rc=search.run_search(["bench"],out,list(speeds),4,10,self.compare,launch,
                                 screen_rounds=2,domination_margin=0.05)
            self.assertEqual(rc,0)
            self.assertEqual(len(calls),14)
            doc=json.loads((out/"summary.json").read_text())
            self.assertEqual(set(doc["deferred"]),{"24"})
            self.assertEqual(doc["deferred"]["24"]["observations"],2)
            self.assertEqual(set(doc["ratios"]),{"off","22","26"})
            self.assertEqual(set(doc["pareto"]),{"22","26"})
            self.assertFalse(doc["release_gate_eligible"])

    def test_dominance_requires_all_axes_and_disjoint_observed_ranges(self):
        rows={"off":[[1,1],[1,1]],"unstable":[[.7,.7],[1.2,1.2]],
              "poor":[[.8,.8],[.85,.85]],"tradeoff":[[2,.5],[2,.5]]}
        decisions=search.deferred_by_dominance(rows,.05,protected={"off"})
        self.assertEqual(set(decisions),{"poor"})
        self.assertEqual(decisions["poor"]["observations"],2)

    def test_campaign_checks_every_model_shard_before_gpu(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            a=root/"m-00001-of-00002.gguf"; b=root/"m-00002-of-00002.gguf"
            a.touch(); b.touch()
            with patch.object(kfd,"read_pswp",return_value={"pswpin":0,"pswpout":0}), \
                 patch.object(kfd.placement,"zero_swap_used",return_value=True):
                state=search.CampaignBoundary(["bench","--model",str(a)])
                b.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError,"artifact changed"):
                    state.check()

    def test_timed_out_campaign_delivers_interrupt_to_detached_gpu_child_owner(self):
        import os, signal, subprocess, sys
        # The outer runner owns a Python process, which (like the actual KFD
        # runner) owns a different session for the GPU executable.
        code="""import os, signal, subprocess, sys
p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(60)"],start_new_session=True)
try:
    open(sys.argv[1],"w").write(str(p.pid))
    p.wait()
except KeyboardInterrupt:
    os.killpg(p.pid,signal.SIGKILL)
    p.wait()
    sys.exit(130)
"""
        with tempfile.TemporaryDirectory() as d:
            pidfile=Path(d)/"pid"
            try:
                with self.assertRaises(subprocess.TimeoutExpired):
                    search._run([sys.executable,"-c",code,str(pidfile)],0.6)
                pid=int(pidfile.read_text())
                with self.assertRaises(ProcessLookupError):
                    os.kill(pid,0)
            finally:
                if pidfile.is_file():
                    pid=int(pidfile.read_text())
                    try:os.killpg(pid,signal.SIGKILL)
                    except ProcessLookupError:pass

    def test_offline_prepare_warms_exact_artifact_cache_without_gpu(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            model=root/"model.gguf"; model.write_bytes(b"mock weights")
            draft=root/"draft.gguf"; draft.write_bytes(b"mock draft")
            exe=root/"bin"; exe.write_bytes(b"mock binary"); exe.chmod(0o700)
            hsaco=root/"hsaco"; hsaco.mkdir(); (hsaco/"a.hsaco").write_bytes(b"module")
            cache=root/"digests.sqlite"
            with patch.object(kfd,"DEFAULT_CACHE",cache),patch.object(kfd,"resolve_card",side_effect=AssertionError("GPU access")):
                first=kfd.prepare_artifacts(exe,hsaco,model,draft)
                second=kfd.prepare_artifacts(exe,hsaco,model,draft)
                self.assertEqual(first["hashes"],second["hashes"])
                self.assertFalse(first["artifacts"][model].cache_hit)
                self.assertTrue(second["artifacts"][model].cache_hit)
                with self.assertRaisesRegex(ValueError,"TARGET SHA-256 MISMATCH"):
                    kfd.prepare_artifacts(exe,hsaco,model,draft,expected_model="0"*64)


if __name__ == "__main__":
    unittest.main()
