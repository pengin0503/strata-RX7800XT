import unittest
from tools import kfd_unified_bench as bench

SETUP = ("setup_embedding", "ffn_owners", "lm_binding", "target_lm_upload", "workspace_draft_repack", "kv", "ib_and_draft")
REQ = ("before_request", "prefill", "decode")

def kfd(phase, rx=100, gtt=20):
    return f"[KFD OWNER PHASE] phase={phase} rx_live={rx} rx_peak={rx+1} gtt_live={gtt} gtt_peak={gtt+2} scope=kfd_owned_BO_bytes\n"

def cuda(phase, n=10, pin=4, host=2, relay=8):
    # Allocation first becomes live at the load boundary; subsequent
    # phases are static except for transient one-byte acquire/retire.
    initial = phase == "ffn_owners"
    return (f"[CUDA OWNER PHASE] phase={phase} nv_live={n} nv_peak={n+1} nv_acquired={n+1 if initial else 1} nv_retired=1 "
            f"pin_live={pin} pin_peak={pin+1} pin_acquired={pin+1 if initial else 1} pin_retired=1 "
            f"relay_host_live={host} relay_host_peak={host+1} relay_host_acquired={host+1 if initial else 1} relay_host_retired=1 "
            f"relay_gtt_live={relay} scope=cuda_owned_payload_and_layer_table\n")

PLAN = "[KFD OWNER PLAN] nv_budget=1000 cuda_pin_budget=50 relay_gtt_bytes=8 scope=placement_estimate_not_allocation\n"

def log(n=2, cuda_on=True):
    def stage(p):
        return kfd(p)+(cuda(p) if cuda_on else "")
    return (stage(SETUP[0]) if not cuda_on else kfd(SETUP[0])) + (PLAN if cuda_on else "") + "".join(map(stage, SETUP[1:]+REQ*n+("cleanup",)))

class OwnerPhases(unittest.TestCase):
    def test_scopes_and_request_order(self):
        rows=[{"id":"a"},{"id":"b"}]
        result=bench.bind_owner_phases(log(),rows,expect_cuda=True)
        self.assertEqual(result["setup"]["target_lm_upload"]["cuda"]["nv_peak"],11)
        self.assertEqual(result["plan_delta"]["cuda_pin_budget_minus_peak"],45)
        self.assertEqual(result["plan_delta"]["relay_gtt_bytes_minus_live"],0)
        self.assertEqual(rows[1]["memory_owner_phases"]["decode"]["kfd"]["gtt_peak"],22)
        self.assertEqual(rows[0]["memory_owner_phases"]["prefill"]["cuda"]["relay_gtt_live"],8)
        self.assertNotIn("rss_bytes",result)
    def test_single_gpu(self):
        rows=[{"id":"a"}]
        result=bench.bind_owner_phases(log(1,False),rows,expect_cuda=False)
        self.assertNotIn("cuda",rows[0]["memory_owner_phases"]["prefill"])
        self.assertIsNone(result["plan_delta"])
    def test_missing_duplicate_bad_range_fail_closed(self):
        good=log()
        for bad in (good.replace(cuda("prefill"),"",1),good+cuda("decode"),good.replace("rx_peak=101","rx_peak=99",1),
                    good.replace("pin_peak=5","pin_peak=18446744073709551616",1),
                    good.replace(PLAN,""),good.replace("phase=cleanup","phase=decode"), good.replace("nv_acquired=11","nv_acquired=12",1), good.replace("nv_peak=11","nv_peak=12",1)):
            rows=[{},{}]
            self.assertIsNone(bench.bind_owner_phases(bad,rows,expect_cuda=True),bad[-500:])
            self.assertNotIn("memory_owner_phases",rows[0])

class TreeYield(unittest.TestCase):
    def test_receipt_partition_and_actual_work(self):
        def trace(adaptive, fanout, n, tokens, ms):
            return (f"[KFD tree yield] fanout={fanout} adaptive={adaptive} verify_rows=32 "
                    f"observed_rounds={n} committed={tokens} compute_wall_ms={ms}\n")
        a=trace(1,4,4,20,100)+trace(1,2,4,24,90)
        rows=[{"decode_tok":64,"spec_rounds":10}]
        self.assertTrue(bench.bind_tree_yield(a,rows,adaptive=True))
        self.assertEqual(rows[0]["tree_yield"]["arms"]["2"]["committed"],24)
        self.assertEqual(rows[0]["tree_yield"]["verify_rows"],32)
        for bad in [a+trace(1,2,1,1,1),a.replace("committed=24","committed=100"),
                    a.replace("observed_rounds=4","observed_rounds=20"),a.replace("adaptive=1","adaptive=0"),
                    a.replace("compute_wall_ms=90","compute_wall_ms=nan")]:
            row={"decode_tok":64,"spec_rounds":10}
            self.assertFalse(bench.bind_tree_yield(bad,[row],adaptive=True))
            self.assertNotIn("tree_yield",row)
        off=trace(0,4,4,20,100)+trace(0,2,0,0,0)
        self.assertTrue(bench.bind_tree_yield(off,rows,adaptive=False))

class SampleScope(unittest.TestCase):
    def test_unavailable_not_zero_and_real_zero_valid(self):
        self.assertIsNone(bench.sampled_bytes_mib({},"gtt_bytes"))
        self.assertIsNone(bench.sampled_bytes_mib({"gtt_bytes":-1},"gtt_bytes"))
        self.assertEqual(bench.sampled_bytes_mib({"gtt_bytes":0},"gtt_bytes"),0)
        self.assertEqual(bench.sampled_bytes_mib({"gtt_bytes":1024*1024},"gtt_bytes"),1)
        self.assertIsNone(bench.read_proc_rss_bytes(-1))
