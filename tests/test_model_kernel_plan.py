"""New-format qualification plans use tensor roles, not names of model files."""
import struct
import tempfile
from pathlib import Path
import unittest
from tools import model_kernel_plan as p


def file(path,tensors,meta=None):
    def st(s):
        b=s.encode();return struct.pack("<Q",len(b))+b
    meta={"general.architecture":"new_arch",**(meta or {})}
    h=bytearray(struct.pack("<4sIQQ",b"GGUF",3,len(tensors),len(meta)))
    for k,v in meta.items():
        h+=st(k)+(struct.pack("<II",4,v) if isinstance(v,int) else struct.pack("<I",8)+st(v))
    at=0
    for name,shape,ty,n in tensors:
        h+=st(name)+struct.pack("<I",len(shape))+struct.pack("<"+"Q"*len(shape),*shape)+struct.pack("<IQ",ty,at)
        at+=(n+31)//32*32
    h+=bytes((-len(h))%32)
    with path.open("wb") as f:
        f.write(h);f.truncate(len(h)+at)
    return path

def expert(layer, hidden=2560, ff=640, ty=2, down=8):
    a=hidden*ff*4
    return [(f"blk.{layer}.ffn_{role}_exps.weight",shape,t,n) for role,shape,t,n in
            [("gate",[hidden,ff,4],ty,a//32*18),("up",[hidden,ff,4],ty,a//32*18),
             ("down",[ff,hidden,4],down,a//32*34)]]

class ModelKernelPlan(unittest.TestCase):
    def test_distinct_layer_pairs_consolidated_by_real_shape(self):
        with tempfile.TemporaryDirectory() as d:
            path=file(Path(d)/"misleading-IQ2.gguf",expert(0)+expert(1)+expert(2,2048,512)+[
                ("blk.0.attn_q.weight",[2048,512],3,2048*512//32*20),
                ("blk.1.attn_q.weight",[2048,512],3,2048*512//32*20)])
            plan=p.inventory(path)
            self.assertEqual(len(plan["experts"]),2)
            self.assertEqual(plan["experts"][1]["layers"],[0,1])
            self.assertEqual(plan["dense"][0]["format"],"Q4_1")
            self.assertEqual(plan["dense"][0]["tensors"],2)
            self.assertFalse(plan["release_gate_eligible"])
            self.assertFalse(plan["model_supported"])

    def test_missing_shard_mixed_gate_up_or_shape_is_not_an_admitted_pair(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            path=file(root/"m-00001-of-00002.gguf",expert(0),{"split.count":2,"split.no":0})
            with self.assertRaises((ValueError,OSError)): p.inventory(path)
            path=file(root/"mixed.gguf",expert(0)[:2])
            result=p.inventory(path)
            self.assertEqual(result["experts"],[])
            self.assertTrue(result["uncovered"])
            rows=expert(0);a=rows[1];rows[1]=(a[0],a[1],6,a[3]//18*22)
            result=p.inventory(file(root/"mixed.gguf",rows))
            self.assertEqual(result["experts"],[])
            self.assertTrue(result["uncovered"])

    def test_backend_catalog_skips_negative_tests_and_batches_pairs(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d)
            exe=r/"native_expert_parity"
            catalog={"tests":[{"command":[str(exe),"--synthetic","q4_0/q8_0"]},
                     {"command":[str(exe),"--synthetic","q6_K/q8_0"],"properties":[{"name":"WILL_FAIL","value":True}]}]}
            plan={"dense":[],"experts":[dict(hidden=2048,ff=512,gate_up="Q4_0",down="Q8_0"),
                dict(hidden=2048,ff=512,gate_up="Q4_0",down="Q8_0"),
                dict(hidden=2048,ff=512,gate_up="Q6_K",down="Q8_0")]}
            bound=p.bind_steps(plan,catalog,r)
            self.assertEqual(len(bound["fixture_commands"]),1)
            cmd=bound["fixture_commands"][0]
            self.assertEqual(cmd["argv"][2:],["q4_0/q8_0"])
            self.assertEqual(cmd["env"],{"Q4KQ_PARITY_EMBD":"2048","Q4KQ_PARITY_FF":"512"})
            self.assertEqual(len(bound["unsupported_expert_groups"]),1)
            self.assertFalse(bound["dense_fixture_registered"])

    def test_build_targets_from_unbuilt_fixture_catalog_ignores_refusal(self):
        data={"dense":[{"selector_available":True}],
              "experts":[{"gate_up":"Q6_K","down":"Q8_0"},{"gate_up":"Q4_K","down":"Q8_0"}]}
        catalog={"tests":[{"name":"native_dense_parity"},
                 {"name":"native_expert_parity_q6_K_q8_0","properties":[{"name":"WILL_FAIL","value":True}]},
                 {"name":"native_expert_parity_refuses_q4_K_q8_0"}]}
        self.assertEqual(p.selected_unbuilt_targets(data,catalog),["native_dense_parity"])
        catalog["tests"].append({"name":"native_expert_parity_q4_K_q8_0"})
        self.assertEqual(p.selected_unbuilt_targets(data,catalog),["native_dense_parity","native_expert_parity"])

    def test_skip_or_missing_receipt_is_never_success(self):
        e={"argv":["/tmp/native_expert_parity","--synthetic","q4_0/q8_0"]}
        done="native_expert_parity: 0 failures\n"
        self.assertFalse(p.receipt_ok(e,"q4_0/q8_0: skipped\n"+done))
        self.assertTrue(p.receipt_ok(e,"synthetic q4_0 /q8_0 blob 123 cpu rel 1e-2 gpu rel 1e-2 cpu-gpu 0 ok\n"+done))
        d={"argv":["/tmp/native_dense_parity","--only=Q4_1"]}
        self.assertFalse(p.receipt_ok(d,"native_dense_parity: 7 cases, 0 failures"))
        log="".join(f"Q4_1 n_in {n} n_out 512 example ok\n" for n in p.DENSE_WIDTHS)
        self.assertTrue(p.receipt_ok(d,log+"native_dense_parity: 7 cases, 0 failures\n"))

    def test_trial_dense_format_uses_its_own_toggle_and_shape_coverage_is_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            plan=p.inventory(file(Path(d)/"m.gguf",[
                ("blk.0.attn_q.weight",[2048,512],3,2048*512//32*20),
                ("blk.1.attn_q.weight",[2048,768],3,2048*768//32*20)]))
            commands=p.dense_steps(plan,Path(d)/"native_dense_parity")
            self.assertEqual(len(commands),1)
            self.assertEqual(commands[0]["env"],{"STRATA_DENSE_Q4_1":"1"})
            self.assertEqual(plan["dense"][0]["exact_fixture_shapes"],[[2048,512]])
            self.assertEqual(plan["dense"][0]["other_shapes"],[[2048,768]])

if __name__=="__main__":
    unittest.main()
