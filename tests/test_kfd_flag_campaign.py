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
            trials={n:dict(name=n,requested=int(n in active),observed_processes=
                    {"batch":{"selected":int(n in active)}} if n!=f.PF_TAIL else {}) for n in flags}
            path.write_text(json.dumps(dict(scope="short-placement-screen",observed_flags=flags,
                       flag_trials=trials,active_trial=active[0] if active else None)))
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

    def test_duplicate_or_unknown_names_fail_before_launch(self):
        for bad in ("",f.SORTED+","+f.SORTED,"unknown"):
            with self.subTest(bad=bad),self.assertRaises(ValueError):f.parse_observed_flags(bad)
        self.assertEqual(f.parse_observed_flags(f.SORTED+","+f.PF_TAIL),[f.SORTED,f.PF_TAIL])

if __name__=="__main__":unittest.main()
