"""One live baseline per round, with no load for a shape that has no eligible receipt."""
import json
import tempfile
from pathlib import Path
import unittest
from tools import kfd_flag_screen as f
from tools import kfd_unified_bench as kfd
from tools import kfd_quick_search as search
from tests.test_kfd_flag_screen import pair

class Campaign(unittest.TestCase):
    def test_shared_report_uses_only_requested_flag_receipt(self):
        a,b=pair()
        name=f.SORTED
        for rep in (a,b):
            rep["flag_trials"]={name:rep.pop("flag_trial"),
                                f.PF_TAIL:dict(name=f.PF_TAIL,requested=0,observed_processes={})}
            rep["observed_flags"]=[name,f.PF_TAIL]
        self.assertTrue(kfd.matched_flag_screen(a,b,name)["comparable"])
        self.assertFalse(kfd.matched_flag_screen(a,b,f.PF_TAIL)["comparable"])
        b["observed_flags"]=[name]
        self.assertFalse(kfd.matched_flag_screen(a,b,name)["comparable"])

    def test_one_baseline_and_no_model_load_for_ineligible_flag(self):
        flags=[f.SORTED,f.PF_TAIL,f.COUNTER_FLAGS[0]]
        calls=[]
        def launch(cmd,timeout,env):
            active=[n for n in flags if env.get(n)=="1"]
            self.assertLessEqual(len(active),1)
            calls.append(active)
            path=Path(cmd[cmd.index("--output")+1])
            def trial(n):
                method,count=("completed-neural-ib","neural") if n==f.SORTED else ("completed-eligible-cuda-executions","eligible")
                return dict(name=n,requested=int(n in active),other_env_sha256="a"*64,
                            observed_processes={"batch":{"selected":int(n in active),"method":method,count:1}} if n!=f.PF_TAIL else {})
            trials={n:trial(n) for n in flags}
            path.write_text(json.dumps(dict(scope="short-placement-screen",observed_flags=flags,
                       flag_trials=trials,active_trial=active[0] if active else None,fixed=[{"spec_rounds":1}])))
            return 0
        def compare(a,b,name):
            return dict(comparable=True,rates={s:{t:dict(candidate_over_baseline=2)
                        for t in ("prefill","decode")} for s in ("fixed","chat")})
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"new"
            rc=search.run_flag_search(["bench"],out,flags,2,60,compare,
                                      lambda a,b:{"comparable":True},launch,parent_env={})
            self.assertEqual(rc,0)
            self.assertEqual(calls,[[],[flags[0]],[flags[2]],[],[flags[2]],[flags[0]]])
            doc=json.loads((out/"summary.json").read_text())
            self.assertEqual(doc["model_load_attempts"],6)
            self.assertEqual(doc["independent_pair_loads"],12)
            self.assertIn(flags[1],doc["skipped"])
            self.assertFalse(doc["release_gate_eligible"])

    def test_two_fresh_rounds_defer_eight_of_ten_flags(self):
        self.check_adaptive_campaign(2,31)

    def test_all_dominated_stops_without_fake_winner(self):
        self.check_adaptive_campaign(0,22)

    def check_adaptive_campaign(self, survivors, expected_calls):
        flags=list(f.FLAGS)
        calls=[]
        def launch(cmd,timeout,env):
            active=next((n for n in flags if env.get(n)=="1"),None)
            calls.append(active)
            path=Path(cmd[cmd.index("--output")+1])
            trials={}
            for n in flags:
                method,count=("completed-neural-ib","neural") if n==f.SORTED else (
                    "completed-eligible-prefill-projections" if n==f.PF_TAIL else
                    "completed-eligible-cuda-executions","eligible")
                if n==f.PF_TAIL: count="eligible"
                trials[n]=dict(name=n,requested=int(n==active),other_env_sha256="a"*64,
                    observed_processes={"batch":{"selected":int(n==active),"method":method,count:1}})
            path.write_text(json.dumps(dict(scope="short-placement-screen",observed_flags=flags,
                    flag_trials=trials,active_trial=active,fixed=[{"spec_rounds":1}])))
            return 0
        def compare(a,b,name):
            ratio=1.2 if name in flags[:survivors] else .8
            return dict(comparable=True,rates={s:{t:dict(candidate_over_baseline=ratio)
                        for t in ("prefill","decode")} for s in ("fixed","chat")})
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"out"
            rc=search.run_flag_search(["bench"],out,flags,5,60,compare,
                lambda a,b:{"comparable":True},launch,parent_env={},screen_rounds=2)
            self.assertEqual(rc,0)
            doc=json.loads((out/"summary.json").read_text())
            self.assertEqual(len(calls),expected_calls)
            self.assertEqual(doc["shared_upper_bound"],55)
            self.assertEqual(doc["candidate_loads_deferred"],(10-survivors)*3)
            self.assertEqual(set(doc["deferred"]),set(flags[survivors:]))
            self.assertEqual(set(doc["ratios"]),set(flags[:survivors]))
            self.assertFalse(doc["release_gate_eligible"])

    def test_corrupt_off_receipt_cannot_trigger_candidate_load(self):
        flags=[f.SORTED]
        calls=[]
        def launch(cmd,timeout,env):
            calls.append(cmd)
            path=Path(cmd[cmd.index("--output")+1])
            path.write_text(json.dumps(dict(scope="short-placement-screen",observed_flags=flags,
                       flag_trials={f.SORTED:dict(name=f.SORTED,requested=0,other_env_sha256="a"*64,
                           observed_processes={"batch":{"method":"completed-neural-ib","selected":4,"neural":4}})},
                       active_trial=None,fixed=[{"spec_rounds":4}])))
            return 0
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"out"
            rc=search.run_flag_search(["bench"],out,flags,1,10,None,
                                      lambda a,b:{"comparable":True},launch,parent_env={})
            self.assertEqual(rc,1)
            self.assertEqual(len(calls),1)
            self.assertIn("malformed OFF adoption",json.loads((out/"summary.json").read_text())["failure"])

    def test_oversized_and_non_ascii_receipt_counts_are_invalid(self):
        name=f.COUNTER_FLAGS[0]
        for value in ("9"*5000,str(1<<64),"١٢"):
            self.assertIsNone(f.observe(name,1,f"[STRATA FLAG] {name} selected={value} eligible={value}",[]))
        self.assertEqual(f.recorded_trial({"flag_trials":[],"observed_flags":[{}]},name),{})

    def test_duplicate_or_unknown_names_fail_before_launch(self):
        for bad in ("",f.SORTED+","+f.SORTED,"unknown"):
            with self.subTest(bad=bad),self.assertRaises(ValueError):f.parse_observed_flags(bad)
        self.assertEqual(f.parse_observed_flags(f.SORTED+","+f.PF_TAIL),[f.SORTED,f.PF_TAIL])

if __name__=="__main__":unittest.main()
