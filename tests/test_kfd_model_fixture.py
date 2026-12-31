"""Native KFD model-free projection intake, physical identity and receipts."""
import tempfile
import subprocess
from pathlib import Path
import unittest
from unittest.mock import patch
from tools import kfd_model_fixture as q


class KfdModelFixture(unittest.TestCase):
    def test_actual_wire_shape_selects_only_aligned_candidate_not_model_admission(self):
        plan={"dense":[{"wire_id":8,"format":"Q8_0","shape_counts":[
            {"shape":[2048,3072],"tensors":2},{"shape":[640,3072],"tensors":1}]}],
            "unclassified":[{"wire_id":8,"format":"Q8_0","role":"blk.*.new.weight","shape":[4096,128],"tensors":3}]}
        out=q.select(plan)
        self.assertTrue(out["selected"])
        self.assertEqual(out["fixed_fixture_shape"],[1024,80])
        self.assertEqual(len(out["aligned_candidates"]),2)
        self.assertEqual(len(out["shape_exclusions"]),1)
        self.assertFalse(out["model_supported"])
        self.assertFalse(out["release_gate_eligible"])

    def test_q4_is_new_capability_not_baseline_ab(self):
        plan={"dense":[{"wire_id":2,"format":"Q4_0","shape_counts":[{"shape":[2048,3072],"tensors":1}]}]}
        out=q.describe(plan)
        self.assertFalse(out["Q8_0"]["selected"])
        self.assertTrue(out["Q4_0"]["selected"])
        self.assertEqual(out["Q4_0"]["comparison_kind"],"new-capability-admission-only")
        self.assertEqual(out["Q4_0"]["build_targets"],["build_kfd_q4_projection_fixture"])

    def test_receipt_requires_every_m_split_actual_device_exact_count_and_unique_footer(self):
        device={"gpu_id":55,"render_minor":128}
        rows="".join(f"[PASS] M={m} S={s}\n" for m,s in q.CASES)
        good=rows+"[STRATA FIXTURE] kfd-block32-v2 format=Q8_0 gpu_id=55 render_minor=128 repack_bytes=87040\nQ8_0 Tile16 M32 parity PASS, 145840 GPU/CPU and bitwise M16 comparisons\n"
        self.assertTrue(q.receipt_ok(device,good))
        self.assertFalse(q.receipt_ok(device,good.replace("[PASS] M=17 S=2\n","")))
        self.assertFalse(q.receipt_ok(device,good.replace("gpu_id=55","gpu_id=56")))
        self.assertFalse(q.receipt_ok(device,good.replace("145840","145839")))
        self.assertFalse(q.receipt_ok(device,good+good))

    def test_same_board_receipt_reuse_binds_both_code_objects_and_never_old_time(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            exe=root/q.TARGET;exe.write_bytes(b"native");exe.chmod(0o700)
            hsaco=root/"hsaco";hsaco.mkdir()
            for name in q.HSACO:(hsaco/name).write_bytes(b"hsaco")
            dep=root/"libc.so";dep.write_bytes(b"lib")
            device={"gpu_id":55,"render_minor":128,"bdf":"0000:01:00.0"}
            rows="".join(f"[PASS] M={m} S={s}\n" for m,s in q.CASES)
            good=rows+"[STRATA FIXTURE] kfd-block32-v2 format=Q8_0 gpu_id=55 render_minor=128 repack_bytes=87040\nQ8_0 Tile16 M32 parity PASS, 145840 GPU/CPU and bitwise M16 comparisons\n"
            def execute(direct=False):
                plan={"dense":[{"wire_id":8,"format":"Q8_0","shape_counts":[
                    {"shape":[2048,3072],"tensors":2}]}]}
                self.assertEqual(q.run(plan,root,reuse_dir=root/"receipts",direct=direct),0)
                return plan["kfd_q8_projection"]
            def reply(argv,**kwargs):
                marker="[STRATA FIXTURE] kfd-block32-m1-direct-v1 format=Q8_0 selected=8 compared=640\n"
                return subprocess.CompletedProcess(argv,0,stdout=good+(marker if "--m1-direct" in argv else ""),stderr="")
            with patch.object(q,"device_identity",return_value=device), \
                 patch("tools.kfd_placement_screen.zero_swap_used",return_value=True), \
                 patch("tools.kfd_unified_bench.read_pswp",return_value={"pswpin":0,"pswpout":0}), \
                 patch("tools.cmake_target_loop.cache_snapshot",return_value={"values":{"STRATA_BUILD_OFFLINE_HSACO":"ON"}}), \
                 patch.object(q.reuse,"linked_dependencies",return_value=[dep]), \
                 patch.object(q.reuse,"boot_identity",return_value="same-boot"), \
                 patch.object(q.subprocess,"run",side_effect=reply) as run:
                first=execute()
                self.assertTrue(first["executed_this_run"])
                second=execute()
                self.assertFalse(second["executed_this_run"])
                self.assertIsNone(second["wall_s"])
                self.assertFalse(second["current_board_execution_complete"])
                self.assertEqual(run.call_count,1)
                (hsaco/q.HSACO[1]).write_bytes(b"other")
                third=execute()
                self.assertTrue(third["executed_this_run"])
                self.assertEqual(run.call_count,2)
                (hsaco/q.DIRECT_HSACO).write_bytes(b"direct")
                direct=execute(True)
                self.assertTrue(direct["executed_this_run"])
                self.assertIn("--m1-direct",direct["argv"])
                self.assertIn(str(hsaco/q.DIRECT_HSACO),direct["artifact_sha256"])
                self.assertFalse(execute(True)["executed_this_run"])
                (hsaco/q.DIRECT_HSACO).write_bytes(b"new direct")
                self.assertTrue(execute(True)["executed_this_run"])
                self.assertEqual(run.call_count,4)
                self.assertFalse(execute()["executed_this_run"])

    def test_direct_receipt_requires_actual_selected_fenced_cases(self):
        device={"gpu_id":55,"render_minor":128}
        rows="".join(f"[PASS] M={m} S={s}\n" for m,s in q.CASES)
        normal=rows+"[STRATA FIXTURE] kfd-block32-v2 format=Q8_0 gpu_id=55 render_minor=128 repack_bytes=87040\nQ8_0 Tile16 M32 parity PASS, 145840 GPU/CPU and bitwise M16 comparisons\n"
        marker="[STRATA FIXTURE] kfd-block32-m1-direct-v1 format=Q8_0 selected=8 compared=640\n"
        self.assertTrue(q.receipt_ok(device,normal))
        self.assertFalse(q.receipt_ok(device,normal,direct=True))
        self.assertTrue(q.receipt_ok(device,normal+marker,direct=True))
        self.assertFalse(q.receipt_ok(device,normal+marker))
        self.assertFalse(q.receipt_ok(device,normal+marker.replace("selected=8","selected=0"),direct=True))
        self.assertFalse(q.receipt_ok(device,normal+marker+marker,direct=True))
        model={"dense":[{"wire_id":8,"format":"Q8_0","shape_counts":[{"shape":[2048,3072],"tensors":1}]}]}
        chosen=q.describe(model,direct=True)
        self.assertIn("glimmer_block32_m1_gfx1101_hsaco",chosen["Q8_0"]["build_targets"])

    def test_both_formats_build_once_and_execute_serially_with_distinct_artifacts(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            exe=root/q.TARGET;exe.write_bytes(b"native");exe.chmod(0o700)
            hsaco=root/"hsaco";hsaco.mkdir()
            for f in q.FORMATS.values():
                for name in f["hsaco"]:(hsaco/name).write_bytes(name.encode())
            device={"gpu_id":55,"render_minor":128}
            def launch(argv,**kwargs):
                fmt="Q4_0" if "--q4_0" in argv else "Q8_0"
                repack_bytes=80*1024//32*q.FORMATS[fmt]["block"]
                rows="".join(f"[PASS] M={m} S={s}\n" for m,s in q.CASES)
                good=rows+f"[STRATA FIXTURE] kfd-block32-v2 format={fmt} gpu_id=55 render_minor=128 repack_bytes={repack_bytes}\n{fmt} Tile16 M32 parity PASS, 145840 GPU/CPU and bitwise M16 comparisons\n"
                return subprocess.CompletedProcess(argv,0,stdout=good,stderr="")
            plan={"dense":[{"wire_id":w,"format":f,"shape_counts":[{"shape":[2048,3072],"tensors":2}]} for w,f in [(8,"Q8_0"),(2,"Q4_0")]]}
            with patch.object(q,"device_identity",return_value=device), \
                 patch("tools.kfd_placement_screen.zero_swap_used",return_value=True), \
                 patch("tools.kfd_unified_bench.read_pswp",return_value={"pswpin":0,"pswpout":0}), \
                 patch("tools.cmake_target_loop.cache_snapshot",return_value={"values":{"STRATA_BUILD_OFFLINE_HSACO":"ON"}}), \
                 patch("tools.cmake_target_loop.run",return_value={"build_runs":1}) as build, \
                 patch.object(q.subprocess,"run",side_effect=launch) as run, \
                 patch.object(q,"fingerprint_many",wraps=q.fingerprint_many) as digest:
                self.assertEqual(q.run(plan,root,build_selected=True),0)
                self.assertEqual(build.call_count,1)
                self.assertEqual(build.call_args.args[3],["build_kfd_q8_projection_fixture","build_kfd_q4_projection_fixture"])
                self.assertEqual(run.call_count,2)
                self.assertNotIn("--q4_0",run.call_args_list[0].args[0])
                self.assertIn("--q4_0",run.call_args_list[1].args[0])
                self.assertEqual(digest.call_count,1) # one batch, same exact shared binary + three distinct objects
                self.assertEqual(len(set(digest.call_args.args[0])),4)
                self.assertEqual(len(plan["kfd_q8_projection"]["artifact_sha256"]),3)
                self.assertEqual(len(plan["kfd_q4_projection"]["artifact_sha256"]),2)

    def test_new_format_modes_require_registry_and_bind_only_their_own_module(self):
        device={"gpu_id":55,"render_minor":128}
        rows="".join(f"[PASS] M={m} S={s}\n" for m,s in q.CASES)
        for fmt,wire,size in (("IQ4_NL",20,46080),("Q4_1",3,51200)):
            cfg=q.FORMATS[fmt]
            model={"dense":[{"wire_id":wire,"format":fmt,"shape_counts":[{"shape":[2048,3072],"tensors":1}]}]}
            self.assertFalse(q.select(model,fmt,{})["selected"])
            registry={wire:{"name":fmt,"required_hsaco":list(cfg["hsaco"]),"required_symbols":list(cfg["symbols"])}}
            with patch.object(q,"load_registry",return_value=registry):
                plan=q.describe(model,direct=True)[fmt]
            self.assertTrue(plan["selected"])
            self.assertEqual(plan["build_targets"],[cfg["target"]])
            self.assertEqual(q.fixture_modules(fmt,True),list(cfg["hsaco"]))
            log=rows+f"[STRATA FIXTURE] kfd-block32-v2 format={fmt} gpu_id=55 render_minor=128 repack_bytes={size}\n{fmt} Tile16 M32 parity PASS, 145840 GPU/CPU and bitwise M16 comparisons\n"
            self.assertTrue(q.receipt_ok(device,log,fmt))
            self.assertFalse(q.receipt_ok(device,log.replace(f"repack_bytes={size}","repack_bytes=87040"),fmt))
            self.assertTrue(q.receipt_ok(device,log+f"[STRATA FIXTURE] kfd-block32-m1-direct-v1 format={fmt} selected=8 compared=640\n",fmt,True))

    def test_fused_gu_receipt_requires_distinct_mode_actual_counts_and_extra_hsaco(self):
        device={"gpu_id":55,"render_minor":128}
        rows="".join(f"[PASS] M={m} S={s}\n" for m,s in q.CASES)
        normal=rows+"[STRATA FIXTURE] kfd-block32-v2 format=Q4_0 gpu_id=55 render_minor=128 repack_bytes=46080\nQ4_0 Tile16 M32 parity PASS, 145840 GPU/CPU and bitwise M16 comparisons\n"
        gu="[STRATA FIXTURE] kfd-block32-fused-gu-v1 format=Q4_0 selected=9 compared=112080 repack_up_bytes=46080\n"
        self.assertTrue(q.receipt_ok(device,normal+gu,"Q4_0",gu=True))
        self.assertFalse(q.receipt_ok(device,normal,"Q4_0",gu=True))
        self.assertFalse(q.receipt_ok(device,normal+gu,"Q4_0"))
        self.assertFalse(q.receipt_ok(device,normal+"[STRATA FIXTURE] kfd-block32-fused-gu-v1 malformed\n","Q4_0"))
        self.assertFalse(q.receipt_ok(device,normal+gu.replace("selected=9","selected=8"),"Q4_0",gu=True))
        m1="[STRATA FIXTURE] kfd-block32-m1-direct-v1 format=Q4_0 selected=8 compared=640\n"
        self.assertTrue(q.receipt_ok(device,normal+m1+gu.replace("selected=9","selected=17").replace("112080","112720"),"Q4_0",True,True))
        self.assertIn(q.GU_HSACO,q.fixture_modules("Q4_0",True,True))
        self.assertIn(q.HSACO[0],q.fixture_modules("Q4_0",False,True))
        self.assertNotIn(q.GU_HSACO,q.fixture_modules("Q4_0",False,False))

    def test_native_device_fails_closed_ambiguous_or_other_gpu(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d);nodes=r/"nodes";nodes.mkdir();drm=r/"drm";drm.mkdir()
            def node(i,minor,gpu_id,simd=240):
                p=nodes/str(i);p.mkdir()
                (p/"gpu_id").write_text(str(gpu_id))
                (p/"properties").write_text(f"gfx_target_version 110001\ndrm_render_minor {minor}\nsimd_count {simd}\nsimd_per_cu 4\n")
                dev=r/f"0000:0{i+1}:00.0";dev.mkdir()
                (dev/"vendor").write_text("0x1002")
                (dev/"mem_info_vram_total").write_text(str(16*1024**3))
                driver=r/"amdgpu";driver.mkdir(exist_ok=True)
                (dev/"driver").symlink_to(driver)
                render=drm/f"renderD{minor}";render.mkdir()
                (render/"device").symlink_to(dev)
            node(0,128,55)
            self.assertEqual(q.device_identity(nodes,drm)["gpu_id"],55)
            node(1,129,56)
            with self.assertRaises(ValueError):q.device_identity(nodes,drm)


if __name__=="__main__":unittest.main()
