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

    def test_related_quantizations_share_identical_primitive_trials(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            a=file(root/"a.gguf",expert(0)+[("blk.0.attn_q.weight",[2048,512],3,2048*512//32*20)])
            b=file(root/"b.gguf",expert(3)+[("blk.5.attn_q.weight",[2048,512],3,2048*512//32*20)])
            with patch.object(p,"GGUFFile",wraps=p.GGUFFile) as scan:
                merged=p.inventory_many([a,b,a])
            self.assertEqual(scan.call_count,2)
            self.assertEqual(len(merged["models"]),2)
            self.assertEqual(merged["duplicate_model_inputs"],[str(a)])
            self.assertEqual(len(merged["experts"]),1)
            self.assertEqual([r["layers"] for r in merged["experts"][0]["sources"]],[[0],[3]])
            self.assertEqual(len(merged["dense"]),1)
            self.assertEqual(merged["dense"][0]["tensors"],2)
            self.assertEqual(len(p.dense_steps(merged,root/"native_dense_parity")),1)
            steps,_=p.expert_steps(merged,root/"native_expert_parity",{"q4_0/q8_0":"q4_0/q8_0"})
            self.assertEqual(len(steps),1)
            self.assertEqual(steps[0]["argv"][2:],["q4_0/q8_0"])
            self.assertFalse(merged["model_supported"])

    def test_more_than_32_complete_shards_and_8_models(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            packs=[]
            for i in range(35):
                packs.append(file(root/f"future-{i+1:05d}-of-00035.gguf",
                                  [(f"blk.{i}.attn_q.weight",[32,4],2,72)],
                                  {"split.count":35,"split.no":i,"split.tensors.count":35}))
            result=p.inventory(packs[-1])
            self.assertEqual(len(result["shards"]),35)
            self.assertEqual(result["dense"][0]["tensors"],35)
            related=[file(root/f"q{i}.gguf",[(f"blk.{i}.attn_q.weight",[32,4],2,72)]) for i in range(10)]
            merged=p.inventory_many(related)
            self.assertEqual(len(merged["models"]),10)
            self.assertEqual(merged["dense"][0]["tensors"],10)

    def test_deduplicated_alias_is_still_watched(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            a=file(root/"a.gguf",[("blk.0.attn_q.weight",[32,4],2,72)])
            b=file(root/"b.gguf",[("blk.1.attn_q.weight",[32,4],2,72)])
            alias=root/"alias.gguf";alias.symlink_to(a)
            original=p.GGUFFile
            def parse(path,*args,**kwargs):
                result=original(path,*args,**kwargs)
                if Path(path)==a:
                    alias.unlink();alias.symlink_to(b)
                return result
            with patch.object(p,"GGUFFile",side_effect=parse),self.assertRaisesRegex(ValueError,"joint intake"):
                p.inventory_many([a,alias])

    def test_declared_split_tensor_count_and_architecture_are_consistent(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            a=root/"pack-00001-of-00002.gguf";b=root/"pack-00002-of-00002.gguf"
            file(a,[("blk.0.attn_q.weight",[32,4],2,72)],{"split.count":2,"split.no":0,"split.tensors.count":2})
            file(b,[("blk.1.attn_q.weight",[32,4],2,72)],{"split.count":2,"split.no":1,"split.tensors.count":3})
            with self.assertRaisesRegex(ValueError,"tensor count"):p.inventory(a)
            file(b,[("blk.1.attn_q.weight",[32,4],2,72)],{"split.count":2,"split.no":1,"split.tensors.count":2})
            self.assertEqual(p.inventory(a)["dense"][0]["tensors"],2)

    def test_both_preflight_does_not_run_one_backend_if_other_has_no_fixture(self):
        from unittest.mock import patch
        from io import StringIO
        from contextlib import redirect_stdout
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);target=file(root/"model.gguf",[("blk.0.attn_q.weight",[32,4],2,72)])
            hip=root/"hip";cuda=root/"cuda";hip.mkdir();cuda.mkdir()
            def prepare(local,build,backend,args):
                local.update(fixture_commands=[],status="NO_POSITIVE_CONFIGURED_FIXTURE" if backend=="cuda" else "READY")
                return backend=="hip"
            with patch.object(p,"verify_no_swap",return_value={"pswpin":0,"pswpout":0}), \
                 patch.object(p,"verify_fixture_devices",return_value=("AMD","NV")), \
                 patch.object(p,"validate_backend"),patch.object(p,"prepare_backend_plan",side_effect=prepare), \
                 patch.object(p,"run_backend_plan",side_effect=AssertionError("cannot start partial pair")),redirect_stdout(StringIO()):
                rc=p.main([str(target),"--backend","both","--hip-build-dir",str(hip),"--cuda-build-dir",str(cuda),
                           "--execute","--amd-uuid","AMD","--nvidia-uuid","NV"])
            self.assertEqual(rc,1)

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

    def test_any_named_shard_and_case_preserved_and_unclassified_only_selects_target(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            a=file(root/"model-00001-of-00002.GGUF",[
                ("blk.0.mystery.weight",[2048,251],3,2048*251//32*20)],
                {"split.count":2,"split.no":0})
            b=file(root/"model-00002-of-00002.GGUF",[
                ("blk.1.mystery.weight",[2048,251],3,2048*251//32*20)],
                {"split.count":2,"split.no":1})
            plan=p.inventory(b)
            self.assertEqual(plan["shards"],[str(a),str(b)])
            self.assertEqual(plan["dense"],[])
            plan["exact_dense_limit"]=4
            self.assertEqual(p.selected_unbuilt_targets(plan,{"tests":[{"name":"native_dense_parity"}]}),
                             ["native_dense_parity"])
            steps=p.dense_steps(plan,root/"native_dense_parity")
            self.assertEqual(steps[0]["argv"][1:],["--only=Q4_1","--shape=2048x251"])
            self.assertFalse(plan["model_supported"])

    def test_bounded_actual_dense_shapes_and_unknown_roles_choose_ranked_unique_cases(self):
        with tempfile.TemporaryDirectory() as d:
            path=file(Path(d)/"m.gguf",[
                ("blk.0.attn_q.weight",[2048,768],3,2048*768//32*20),
                ("blk.1.attn_q.weight",[2048,768],3,2048*768//32*20),
                ("blk.0.new_op.weight",[2048,257],3,2048*257//32*20),
                ("blk.1.new_op.weight",[2048,257],3,2048*257//32*20),
                ("blk.2.new_op.weight",[2048,257],3,2048*257//32*20),
                ("blk.0.attn_k.weight",[2048,2048],3,2048*2048//32*20)])
            plan=p.inventory(path)
            plan["exact_dense_limit"]=2
            steps=p.dense_steps(plan,Path(d)/"native_dense_parity")
            self.assertEqual(len(steps),2)
            self.assertEqual(steps[0]["argv"][1:],["--only=Q4_1"])
            self.assertEqual(steps[1]["argv"][1:],["--only=Q4_1","--shape=2048x257","--shape=2048x768"])
            self.assertEqual(steps[1]["env"],{"STRATA_DENSE_Q4_1":"1"})
            self.assertTrue(plan["dense_shape_selection"]["skipped"])
            self.assertFalse(plan["model_supported"])

    def test_explicit_dense_receipt_requires_all_shapes_and_exact_case_count(self):
        step={"argv":["/tmp/native_dense_parity","--only=Q4_1","--shape=2048x257","--shape=2048x768"]}
        good="Q4_1 n_in 2048 n_out 257 example ok\nQ4_1 n_in 2048 n_out 768 example ok\nnative_dense_parity: 2 cases, 0 failures\n"
        self.assertTrue(p.receipt_ok(step,good))
        self.assertFalse(p.receipt_ok(step,good.replace("768","512")))
        self.assertFalse(p.receipt_ok(step,good.replace("2 cases","3 cases")))
        self.assertFalse(p.receipt_ok(step,good+good))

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
