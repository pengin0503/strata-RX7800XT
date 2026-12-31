"""Native KFD/CUDA fixture orchestration: one build, serial device use."""
from pathlib import Path
import tempfile
import os
import unittest
from unittest.mock import patch
from tools import native_both_model_fixture as both


class NativeBoth(unittest.TestCase):
    def assets(self,root,direct=False,cuda=True):
        hsaco=root/"hsaco";hsaco.mkdir()
        for p in (root/both.kfd.TARGET,*([root/both.cuda.TARGET] if cuda else [])):
            p.write_bytes(b"binary");p.chmod(0o700)
        for name in both.kfd.fixture_modules("Q8_0",direct):(hsaco/name).write_bytes(b"module")

    def plan(self):
        return dict(dense=[dict(wire_id=8,format="Q8_0",shape_counts=[dict(shape=[2048,3072],tensors=2)])],
                    native_ffn_triplets=[dict(kind="dense",hidden=2048,ff=1024,wire_ids=[8,8,8])])

    def test_selected_both_build_once_serial_and_prior_evidence_not_current(self):
        with tempfile.TemporaryDirectory() as d:
            plan=self.plan();root=Path(d);visits=[];self.assets(root,direct=True)
            dev=dict(gpu_id=55,render_minor=128,bdf="amd")
            def amd_run(p,b,**kw):
                self.assertFalse(kw["build_selected"])
                visits.append("kfd")
                p["kfd_q8_projection"].update(current_board_execution_complete=True,synthetic_receipt_ok=True)
                return 0
            def nv_run(p,b,u,**kw):
                self.assertFalse(kw["build_selected"])
                visits.append("cuda")
                p["native_cuda_ffn"].update(current_board_execution_complete=False,
                    results=[dict(executed_this_run=False,synthetic_receipt_ok=True)])
                return 0
            with patch.object(both.kfd,"device_identity",return_value=dev), \
                 patch("tools.strata_mixed_native_config.verify_nv_gpu",return_value=("GPU-id","bdf")), \
                 patch("tools.kfd_placement_screen.zero_swap_used",return_value=True), \
                 patch("tools.kfd_unified_bench.read_pswp",return_value={"pswpin":0,"pswpout":0}), \
                 patch("tools.cmake_target_loop.cache_snapshot",return_value={"values":{"STRATA_BUILD_OFFLINE_HSACO":"ON","STRATA_KFD_ENABLE_CUDA_SM86":"ON"}}), \
                 patch("tools.cmake_target_loop.run",return_value={"build_runs":1}) as build, \
                 patch.object(both.kfd,"run",side_effect=amd_run), \
                 patch.object(both.cuda,"run",side_effect=nv_run):
                self.assertEqual(both.run(plan,root,"GPU-id",build_selected=True,direct=True),0)
                self.assertEqual(visits,["kfd","cuda"])
                self.assertEqual(build.call_count,1)
                self.assertEqual(build.call_args.args[3],["build_kfd_q8_projection_fixture",
                    "glimmer_block32_m1_gfx1101_hsaco","bench_cuda_q8_ffn_sm86"])
                self.assertFalse(plan["native_both"]["current_board_execution_complete"])
                self.assertFalse(plan["native_both"]["release_gate_eligible"])

    def test_global_swap_change_stops_second_gpu(self):
        with tempfile.TemporaryDirectory() as d:
            plan=self.plan();root=Path(d);self.assets(root)
            dev=dict(gpu_id=55,render_minor=128,bdf="amd")
            swap={"pswpin":0,"pswpout":0}
            def amd_run(p,b,**kw):
                p["kfd_q8_projection"].update(current_board_execution_complete=True,synthetic_receipt_ok=True)
                swap["pswpout"]=1
                return 0
            with patch.object(both.kfd,"device_identity",return_value=dev), \
                 patch("tools.strata_mixed_native_config.verify_nv_gpu",return_value=("GPU-id","bdf")), \
                 patch("tools.kfd_placement_screen.zero_swap_used",return_value=True), \
                 patch("tools.kfd_unified_bench.read_pswp",side_effect=lambda:dict(swap)), \
                 patch("tools.cmake_target_loop.cache_snapshot",return_value={"values":{"STRATA_BUILD_OFFLINE_HSACO":"ON","STRATA_KFD_ENABLE_CUDA_SM86":"ON"}}), \
                 patch.object(both.kfd,"run",side_effect=amd_run),patch.object(both.cuda,"run") as nv:
                self.assertEqual(both.run(plan,root,"GPU-id"),1)
                nv.assert_not_called()
                self.assertFalse(plan["native_both"]["current_board_execution_complete"])
                self.assertFalse(plan["kfd_q8_projection"]["synthetic_receipt_ok"])

    def test_artifact_change_between_gpu_backends_cancels_second_load(self):
        with tempfile.TemporaryDirectory() as d:
            plan=self.plan();root=Path(d);self.assets(root)
            def amd_run(p,b,**kw):
                p["kfd_q8_projection"].update(current_board_execution_complete=True,synthetic_receipt_ok=True)
                nv_exe=root/both.cuda.TARGET
                old=nv_exe.stat()
                nv_exe.write_bytes(b"change")
                os.utime(nv_exe,ns=(old.st_atime_ns,old.st_mtime_ns))
                return 0
            with patch.object(both.kfd,"device_identity",return_value={"gpu_id":55}), \
                 patch("tools.strata_mixed_native_config.verify_nv_gpu",return_value=("GPU-id","bdf")), \
                 patch("tools.kfd_placement_screen.zero_swap_used",return_value=True), \
                 patch("tools.kfd_unified_bench.read_pswp",return_value={"pswpin":0,"pswpout":0}), \
                 patch("tools.cmake_target_loop.cache_snapshot",return_value={"values":{"STRATA_BUILD_OFFLINE_HSACO":"ON","STRATA_KFD_ENABLE_CUDA_SM86":"ON"}}), \
                 patch.object(both.kfd,"run",side_effect=amd_run),patch.object(both.cuda,"run") as cuda:
                self.assertEqual(both.run(plan,root,"GPU-id"),1)
                cuda.assert_not_called()
                self.assertFalse(plan["kfd_q8_projection"]["synthetic_receipt_ok"])
                self.assertFalse(plan["native_both"]["current_board_execution_complete"])

    def test_missing_second_executable_prevents_first_gpu_load(self):
        with tempfile.TemporaryDirectory() as d:
            plan=self.plan();root=Path(d);self.assets(root,cuda=False)
            with patch.object(both.kfd,"device_identity",return_value={"gpu_id":55}), \
                 patch("tools.strata_mixed_native_config.verify_nv_gpu",return_value=("GPU-id","bdf")), \
                 patch("tools.kfd_placement_screen.zero_swap_used",return_value=True), \
                 patch("tools.kfd_unified_bench.read_pswp",return_value={"pswpin":0,"pswpout":0}), \
                 patch("tools.cmake_target_loop.cache_snapshot",return_value={"values":{"STRATA_BUILD_OFFLINE_HSACO":"ON","STRATA_KFD_ENABLE_CUDA_SM86":"ON"}}), \
                 patch.object(both.kfd,"run") as amd,patch.object(both.cuda,"run") as cuda:
                with self.assertRaisesRegex(ValueError,"missing"):
                    both.run(plan,root,"GPU-id")
                amd.assert_not_called();cuda.assert_not_called()

    def test_single_matching_backend_never_probes_unrelated_gpu(self):
        with tempfile.TemporaryDirectory() as d:
            plan=self.plan();del plan["native_ffn_triplets"];self.assets(Path(d),cuda=False)
            with patch.object(both.kfd,"device_identity",return_value={"gpu_id":55}), \
                 patch("tools.strata_mixed_native_config.verify_nv_gpu") as nv, \
                 patch("tools.kfd_placement_screen.zero_swap_used",return_value=True), \
                 patch("tools.kfd_unified_bench.read_pswp",return_value={"pswpin":0,"pswpout":0}), \
                 patch("tools.cmake_target_loop.cache_snapshot",return_value={"values":{"STRATA_BUILD_OFFLINE_HSACO":"ON","STRATA_KFD_ENABLE_CUDA_SM86":"OFF"}}), \
                 patch.object(both.kfd,"run",return_value=0),patch.object(both.cuda,"run") as cuda:
                self.assertEqual(both.run(plan,Path(d),None),0)
                nv.assert_not_called();cuda.assert_not_called()


if __name__=="__main__":unittest.main()
