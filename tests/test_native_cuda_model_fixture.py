"""Native SM86 fixture selection uses real FFN triples and actual UUID receipts."""
import tempfile
import subprocess
from unittest.mock import patch
from pathlib import Path
import unittest
from tools import native_cuda_model_fixture as nv
from tools import model_kernel_plan as plan
from test_model_kernel_plan import file


def dense_ffn(layer,h,f,g=8,u=8,d=8,kind=""):
    rows=[]
    for role,shape,ty in (("gate",[h,f],g),("up",[h,f],u),("down",[f,h],d)):
        rows.append((f"blk.{layer}.ffn_{role}{kind}.weight",shape,ty,
                     h*f//32*(34 if ty==8 else 18)))
    return rows


def log(mode,uuid):
    out=[]
    for g,u,d in nv.TRIPLES[mode]:
        out.append(f"[BLOCK32 FIXTURE] gate={g} up={u} down={d}")
        for m in nv.ROWS:
            for lane in ("i8","f16","out-f16",*(["graph"] if m in (1,16) else [])):
                out.append(f"block32 {lane} M={m} relative_l2=0.001 max_abs_error=0.0001 max_ref=1")
        out.append("[PASS] SM86 synthetic block32 FFN")
    out.append(f"[STRATA FIXTURE] native-sm86-block32-v1 format={mode} uuid={uuid}")
    return "\n".join(out)+"\n"


def batch_log(triplets,uuid):
    out=[]
    for g,u,d in triplets:
        out.append(f"[BLOCK32 FIXTURE] gate={g} up={u} down={d}")
        for m in nv.ROWS:
            for lane in ("i8","f16","out-f16",*(["graph"] if m in (1,16) else [])):
                out.append(f"block32 {lane} M={m} relative_l2=0.001 max_abs_error=0.0001 max_ref=1")
        out.append("[PASS] SM86 synthetic block32 FFN")
        out.append(f"[STRATA FIXTURE] native-sm86-block32-triplet-v1 gate={g} up={u} down={d} uuid={uuid}")
    out.append(f"[STRATA FIXTURE] native-sm86-block32-triplet-batch-v1 count={len(triplets)} uuid={uuid}")
    return "\n".join(out)+"\n"


def parse_cli(argv):
    return [tuple(map(int,argv[i+1:i+4])) for i,arg in enumerate(argv) if arg=="--triplet"]


class NativeCudaFixture(unittest.TestCase):
    def test_real_dense_and_shared_ffn_triples_mixed_and_incomplete(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            a=file(root/"a.gguf",dense_ffn(0,2048,1024)+dense_ffn(1,2048,1024,2,8,8,"_shexp")+
                   dense_ffn(2,2048,1024,8,8,2)+dense_ffn(3,2048,640)+dense_ffn(4,2048,1024)[:1])
            b=file(root/"b.gguf",dense_ffn(5,2048,1024))
            inv=plan.inventory_many([a,b])
            result=nv.select(inv)
            self.assertEqual(result["selected_modes"],["Q8_0","Q4_0"])
            self.assertEqual(len(result["exact_quant_triplets"]),2)
            self.assertEqual(len(result["other_quant_triplets"]),1)
            self.assertEqual(len(result["shape_exclusions"]),1)
            self.assertFalse(result["model_supported"])
            self.assertTrue(inv["native_ffn_uncovered"])

    def test_native_cuda_serial_execution_and_prior_receipts_bind_device_and_binary(self):
        uuid="GPU-01234567-89ab-cdef-0123-456789abcdef"
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);exe=root/nv.TARGET
            exe.write_bytes(b"binary");exe.chmod(0o700)
            dep=root/"libcuda.so";dep.write_bytes(b"driver")
            def reply(argv,**kwargs):
                self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"],uuid)
                return subprocess.CompletedProcess(argv,0,stdout=batch_log(parse_cli(argv),uuid),stderr="")
            def execute():
                p={"native_ffn_triplets":[{"kind":"dense","hidden":2048,"ff":1024,"wire_ids":[8,8,8]},
                                          {"kind":"shared","hidden":2048,"ff":1024,"wire_ids":[2,8,8]}]}
                self.assertEqual(nv.run(p,root,uuid,build_selected=True,reuse_dir=root/"cache"),0)
                return p["native_cuda_ffn"]
            with patch("tools.kfd_placement_screen.zero_swap_used",return_value=True), \
                 patch("tools.kfd_unified_bench.read_pswp",return_value={"pswpin":0,"pswpout":0}), \
                 patch("tools.strata_mixed_native_config.verify_nv_gpu",return_value=(uuid,"bdf")), \
                 patch("tools.cmake_target_loop.cache_snapshot",return_value={"values":{"STRATA_KFD_ENABLE_CUDA_SM86":"ON"}}), \
                 patch("tools.cmake_target_loop.run",return_value={"build_runs":1}) as build, \
                 patch.object(nv.reuse,"linked_dependencies",return_value=[dep]), \
                 patch.object(nv.reuse,"boot_identity",return_value="boot"), \
                 patch.object(nv.subprocess,"run",side_effect=reply) as run:
                first=execute()
                self.assertTrue(first["current_board_execution_complete"])
                self.assertEqual(run.call_count,1)
                self.assertEqual(set(parse_cli(run.call_args.args[0])),set(nv.TRIPLES["Q8_0"]+nv.TRIPLES["Q4_0"]))
                self.assertEqual(build.call_count,1)
                second=execute()
                self.assertFalse(second["current_board_execution_complete"])
                self.assertTrue(all(row["wall_s"] is None for row in second["results"]))
                self.assertEqual(run.call_count,1)
                dep.write_bytes(b"updated")
                third=execute()
                self.assertTrue(third["current_board_execution_complete"])
                self.assertEqual(run.call_count,2)

    def test_partial_triplet_cache_batches_only_misses_and_bounds_eight(self):
        import itertools
        uuid="GPU-01234567-89ab-cdef-0123-456789abcdef"
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);exe=root/nv.TARGET
            exe.write_bytes(b"native");exe.chmod(0o700)
            dep=root/"libcuda.so";dep.write_bytes(b"driver")
            records={w:dict(name=n,cuda_enable_env=e) for w,(n,e) in nv.WIRES.items()}
            def reply(argv,**kwargs):
                triplets=parse_cli(argv)
                self.assertLessEqual(len(triplets),8)
                return subprocess.CompletedProcess(argv,0,stdout=batch_log(triplets,uuid),stderr="")
            def execute(triplets):
                p={"native_ffn_triplets":[{"kind":"dense","hidden":2048,"ff":1024,"wire_ids":list(t)} for t in triplets]}
                self.assertEqual(nv.run(p,root,uuid,reuse_dir=root/"cache",exact=True),0)
                return p["native_cuda_ffn"]
            with patch.object(nv,"load_registry",return_value=records), \
                 patch("tools.kfd_placement_screen.zero_swap_used",return_value=True), \
                 patch("tools.kfd_unified_bench.read_pswp",return_value={"pswpin":0,"pswpout":0}), \
                 patch("tools.strata_mixed_native_config.verify_nv_gpu",return_value=(uuid,"bdf")), \
                 patch("tools.cmake_target_loop.cache_snapshot",return_value={"values":{"STRATA_KFD_ENABLE_CUDA_SM86":"ON"}}), \
                 patch.object(nv.reuse,"linked_dependencies",return_value=[dep]), \
                 patch.object(nv.reuse,"boot_identity",return_value="boot"), \
                 patch.object(nv.subprocess,"run",side_effect=reply) as run:
                actual=list(itertools.product((2,3,8,20),repeat=3))[:10]
                first=execute(actual)
                self.assertEqual([len(parse_cli(c.args[0])) for c in run.call_args_list],[8,2])
                new=(20,3,8)
                before=run.call_count
                second=execute([actual[1],actual[9],new])
                self.assertEqual(run.call_count-before,1)
                self.assertEqual(parse_cli(run.call_args.args[0]),[new])
                self.assertEqual(sum(r["executed_this_run"] is False for r in second["results"]),2)
                self.assertFalse(second["current_board_execution_complete"])
                self.assertTrue(all(r["wall_s"] is None for r in second["results"] if not r["executed_this_run"]))
                before=run.call_count
                execute([new,actual[9]])
                self.assertEqual(run.call_count,before)

    def test_exact_batch_receipt_all_members_uuid_and_missing_footer(self):
        uuid="GPU-01234567-89ab-cdef-0123-456789abcdef"
        tri=[(3,20,8),(8,2,2)]
        good=batch_log(tri,uuid)
        self.assertEqual(nv.batch_receipts(uuid,good),tri)
        self.assertIsNone(nv.batch_receipts(uuid,good.replace("count=2","count=1")))
        self.assertIsNone(nv.batch_receipts(uuid,good.replace("gate=3 up=20 down=8 uuid","gate=3 up=8 down=8 uuid")))
        self.assertIsNone(nv.batch_receipts(uuid,good.replace("relative_l2=0.001","relative_l2=nan",1)))
        self.assertIsNone(nv.batch_receipts(uuid,good+good))
        self.assertIsNone(nv.batch_receipts(uuid,good.replace("[BLOCK32 FIXTURE] gate=3","[STRATA FIXTURE] native-sm86-block32-triplet-v1 broken\n[BLOCK32 FIXTURE] gate=3",1)))
        self.assertIsNone(nv.batch_receipts(uuid,batch_log([tri[0],tri[0]],uuid)))

    def test_new_registry_modes_and_exact_screen_preserves_explicit_scope(self):
        records={wire:dict(name=name,cuda_enable_env=env) for wire,(name,env) in nv.WIRES.items()}
        model={"native_ffn_triplets":[{"kind":"dense","hidden":2048,"ff":1024,"wire_ids":[3,20,8]},
                                      {"kind":"shared","hidden":2048,"ff":1024,"wire_ids":[20,3,8]}]}
        with patch.object(nv,"load_registry",return_value=records):
            full=nv.select(model)
            small=nv.select(model,exact=True)
        self.assertEqual(full["selected_modes"],["Q4_1"])
        self.assertTrue(full["legacy_preset_coverage_retained"])
        self.assertEqual(set(map(tuple,full["requested_triplets"])),set(nv.TRIPLES["Q4_1"])|{(20,3,8)})
        self.assertFalse(small["legacy_preset_coverage_retained"])
        self.assertEqual(set(map(tuple,small["requested_triplets"])),{(3,20,8),(20,3,8)})
        self.assertFalse(small["release_gate_eligible"])
        del records[20]
        with patch.object(nv,"load_registry",return_value=records):
            self.assertFalse(nv.select(model)["requested_triplets"])

    def test_receipt_all_modes_and_uuid_full_finite_numerics(self):
        uuid="GPU-01234567-89ab-cdef-0123-456789abcdef"
        good=log("Q4_0",uuid)
        self.assertTrue(nv.receipt_ok("Q4_0",uuid,good))
        self.assertFalse(nv.receipt_ok("Q8_0",uuid,good))
        self.assertFalse(nv.receipt_ok("Q4_0",uuid,good.replace("relative_l2=0.001","relative_l2=nan",1)))
        self.assertFalse(nv.receipt_ok("Q4_0",uuid,good.replace("relative_l2=0.001","relative_l2=0.004",1)))
        self.assertFalse(nv.receipt_ok("Q4_0",uuid,good.replace("max_abs_error=0.0001","max_abs_error=0.1",1)))
        self.assertFalse(nv.receipt_ok("Q4_0",uuid,good.replace("graph M=16","graph M=17",1)))
        self.assertFalse(nv.receipt_ok("Q4_0",uuid,good.replace(uuid,uuid[:-1]+"a")))
        self.assertFalse(nv.receipt_ok("Q4_0",uuid,good+good))


if __name__=="__main__":unittest.main()
