"""Single opt-in flag comparison must not turn a no-op into a speedup."""
import copy
import unittest
from tools import kfd_unified_bench as kfd
from tests.test_kfd_placement_screen import report

NAME="STRATA_GLIMMER_DF2_SORTED_MERGE"

def pair():
    a,b=report(),report()
    for rep, on in ((a,False),(b,True)):
        rep.update(scope="short-placement-screen",ffn_split_nv=0,gpu2_graph_disabled=False,
                   dflash2="tree",kv_2bit=False,wmma_tail=False)
        for s in ("fixed","chat","needle"):
            for row in rep[s]:
                row["spec_rounds"]=2
        rep["placement_context"]["env_sha256"]=("b" if on else "a")*64
        rep["flag_trial"]=dict(name=NAME,requested=int(on),other_env_sha256="c"*64,
                               observed_processes={"batch":dict(method="completed-neural-ib",
                                                                  selected=4 if on else 0,neural=4)})
    return a,b

class FlagScreen(unittest.TestCase):
    def test_separate_mode_keeps_placement_comparison_strict(self):
        a,b=pair()
        for s in ("fixed","chat","needle"):
            for r in b[s]: r.update(decode_ms=25,decode_tok_s=160)
        self.assertFalse(kfd.matched_placement_screen(a,b)["comparable"])
        d=kfd.matched_flag_screen(a,b,NAME)
        self.assertTrue(d["comparable"])
        self.assertEqual(d["rates"]["fixed"]["decode"]["candidate_over_baseline"],2)
        self.assertFalse(d["release_gate_eligible"])

    def test_other_flags_artifacts_adoption_and_work_must_match(self):
        changes=[
            lambda b:b["flag_trial"].update(other_env_sha256="d"*64),
            lambda b:b["flag_trial"].update(requested=0),
            lambda b:b["flag_trial"]["observed_processes"]["batch"].update(selected=0),
            lambda b:b["flag_trial"]["observed_processes"]["batch"].update(neural=0),
            lambda b:b["flag_trial"]["observed_processes"]["batch"].update(method="env-requested"),
            lambda b:b["flag_trial"].update(name="STRATA_SOMETHING"),
            lambda b:b["hashes"].update(binary="b"*64),
            lambda b:b["placement_context"]["amd"].update(width=8),
            lambda b:b["placement_context"].update(flags=["changed"]),
            lambda b:b.update(gpu2="auto"),
            lambda b:b.update(gpu2_graph_disabled=True),
            lambda b:b.update(gpu2_plans={"batch":"cuda 33/78 FP16"}),
            lambda b:b["fixed"][0].update(spec_rounds=3),
            lambda b:b["fixed"][0].pop("spec_rounds"),
            lambda b:b.pop("flag_trial")]
        for mutate in changes:
            a,b=pair();mutate(b)
            with self.subTest(mutate=mutate):
                d=kfd.matched_flag_screen(a,b,NAME)
                self.assertFalse(d["comparable"])
                self.assertIsNone(d["rates"])

    def test_pf_compares_only_completed_opportunities(self):
        from tools import kfd_flag_screen as f
        name=f.PF_TAIL
        a,b=pair()
        for rep,on in ((a,False),(b,True)):
            rep["flag_trial"].update(name=name,observed_processes={"batch":dict(
                method="completed-eligible-prefill-projections",eligible=12,selected=12 if on else 0)})
        self.assertTrue(kfd.matched_flag_screen(a,b,name)["comparable"])
        b["flag_trial"]["observed_processes"]["batch"]["eligible"]=13
        self.assertFalse(kfd.matched_flag_screen(a,b,name)["comparable"])
        b["flag_trial"]["observed_processes"]["batch"]["selected"]=13
        self.assertFalse(kfd.matched_flag_screen(a,b,name)["comparable"])
        line="[STRATA FLAG] "+name+" selected=12 eligible=12"
        self.assertEqual(f.observe(name,1,line,[])["selected"],12)
        self.assertIsNone(f.observe(name,1,line.replace("eligible=12","eligible=0"),[]))
        self.assertIsNone(f.observe(name,1,line.replace("selected=12","selected=0"),[]))
        self.assertIsNone(f.observe(name,1,line+"\n"+line,[]))

    def test_cuda_receipt_requires_eligible_same_count_and_real_cuda_plan(self):
        from tools import kfd_flag_screen as f
        name=f.COUNTER_FLAGS[0]
        a,b=pair()
        for rep,on in ((a,False),(b,True)):
            rep.update(gpu2="cuda",gpu2_plans={"batch":"cuda 22/78 FP16"})
            for suite in ("fixed","chat","needle"):
                for row in rep[suite]:row["peak_nv_vram_mib"]=500
            rep["flag_trial"].update(name=name,observed_processes={"batch":dict(
                method="completed-eligible-cuda-executions",eligible=12,selected=12 if on else 0)})
        self.assertTrue(kfd.matched_flag_screen(a,b,name)["comparable"])
        b["flag_trial"]["observed_processes"]["batch"].update(eligible=13,selected=13)
        self.assertFalse(kfd.matched_flag_screen(a,b,name)["comparable"])
        line="[STRATA FLAG] "+name+" selected=12 eligible=12"
        self.assertIsNotNone(f.observe(name,1,line,[]))
        self.assertIsNone(f.observe(name,1,line.replace("eligible=12","eligible=0"),[]))
        self.assertIsNone(f.observe(name,1,line.split(" eligible=")[0],[]))
        self.assertIsNone(f.observe(name,1,line+"\n"+line,[]))

    def test_q6_fusion_observation_uses_completed_cuda_work(self):
        from tools import kfd_flag_screen as f
        name="STRATA_CUDA_SM86_FUSE_Q6_GU"
        self.assertIn(name,f.OBSERVABLE_FLAGS)
        line="[STRATA FLAG] "+name+" selected=12 eligible=12"
        self.assertEqual(f.observe(name,1,line,[])["method"],"completed-eligible-cuda-executions")
        self.assertIsNone(f.observe(name,1,line.replace("selected=12","selected=11"),[]))

    def test_real_sorted_acceptance_not_startup_request(self):
        from tools import kfd_flag_screen as flags
        a,b=pair()
        rows=b["fixed"]+b["chat"]+b["needle"]
        active="[KFD DF2] sorted-head wave top16 merge active\n"
        receipt="[STRATA FLAG] "+NAME+" selected=4 neural=4\n"
        self.assertIsNone(flags.observe(NAME,1,active,rows))
        self.assertEqual(flags.observe(NAME,1,active+receipt,rows)["selected"],4)
        self.assertIsNone(flags.observe(NAME,1,"[WARN] Sorted-head top16 needs the spill-free gfx1101 HSACO; using legacy merge\n",rows))
        self.assertIsNone(flags.observe(NAME,1,receipt,[dict(spec_rounds=0)]))
        self.assertIsNone(flags.observe(NAME,0,receipt,rows))
        self.assertEqual(flags.observe(NAME,0,receipt.replace("selected=4","selected=0"),rows)["selected"],0)
        self.assertIsNone(flags.observe(NAME,1,receipt+receipt,rows))

if __name__=="__main__":
    unittest.main()
