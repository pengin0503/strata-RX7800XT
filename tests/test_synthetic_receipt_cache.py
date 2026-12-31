"""Only identical successful model-free fixture receipts can be reused."""
import os
import subprocess
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tools import model_kernel_plan as plan
from tools import synthetic_receipt_cache as c


class Reuse(unittest.TestCase):
    def test_key_binds_gpu_boot_env_args_and_dependency_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);exe=root/"fixture";exe.write_bytes(b"binary")
            dep=root/"lib.so";dep.write_bytes(b"driver")
            def key(gpu="uuid",boot="boot",env=None,args=None):
                return c.identity(exe, args or [str(exe),"--only=Q4_1"],env or {"A":"1"},
                                  root,"hip",gpu,boot,[dep])
            a=key()
            for b in (key(gpu="other"),key(boot="next"),key(env={"A":"0"}),key(args=["x","y"])):
                self.assertNotEqual(a.key,b.key)
            prev=dep.stat();dep.write_bytes(b"DRIVER")
            os.utime(dep,ns=(prev.st_atime_ns,prev.st_mtime_ns))
            self.assertNotEqual(a.key,key().key)
            self.assertFalse(a.current())

    def test_positive_complete_receipt_not_missing_or_failed_or_corrupt(self):
        step={"argv":["/build/native_expert_parity","--synthetic","q4_0/q8_0"]}
        good="synthetic q4_0 /q8_0 blob 123 cpu rel 1e-2 gpu rel 1e-2 cpu-gpu 0 ok\nnative_expert_parity: 0 failures\n"
        with tempfile.TemporaryDirectory() as d:
            cache=c.ReceiptStore(Path(d)/"receipts")
            key="a"*64
            self.assertIsNone(cache.find(key,lambda log:plan.receipt_ok(step,log)))
            cache.save(key,"native_expert_parity: 0 failures\n")
            self.assertIsNone(cache.find(key,lambda log:plan.receipt_ok(step,log)))
            cache.save(key,good)
            self.assertEqual(cache.find(key,lambda log:plan.receipt_ok(step,log))["stdout"],good)
            (cache.root/(key+".json")).write_text("bad json")
            self.assertIsNone(cache.find(key,lambda log:True))

    def test_execution_uses_cached_evidence_without_fabricating_board_time(self):
        step={"argv":[],"env":{}}
        good="synthetic q4_0 /q8_0 blob 123 cpu rel 1e-2 gpu rel 1e-2 cpu-gpu 0 ok\nnative_expert_parity: 0 failures\n"
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            exe=root/"native_expert_parity";exe.write_bytes(b"fixture")
            dep=root/"driver";dep.write_bytes(b"first")
            step["argv"]=[str(exe),"--synthetic","q4_0/q8_0"]
            with patch("tools.strata_mixed_native_config.gpu_pair",return_value=("AMD","NV","BDF")), \
                 patch("tools.kfd_placement_screen.zero_swap_used",return_value=True), \
                 patch("tools.kfd_unified_bench.read_pswp",return_value={"pswpin":0,"pswpout":0}), \
                 patch.object(plan,"validate_backend"), patch.object(c,"boot_identity",return_value="boot"), \
                 patch.object(c,"linked_dependencies",return_value=[dep]), \
                 patch.object(plan.subprocess,"run",return_value=subprocess.CompletedProcess([],0,stdout=good,stderr="")) as run:
                def execute():
                    data=dict(fixture_commands=[step])
                    self.assertEqual(plan.execute_steps(data,root,"hip","AMD","NV",60,root/"cache"),0)
                    return data["results"][0]
                first=execute()
                self.assertTrue(first["executed_this_run"])
                second=execute()
                self.assertFalse(second["executed_this_run"])
                self.assertIsNone(second["wall_s"])
                self.assertEqual(run.call_count,1)
                dep.write_bytes(b"second")
                third=execute()
                self.assertTrue(third["executed_this_run"])
                self.assertEqual(run.call_count,2)

    def test_unknown_loader_inventory_does_not_reuse(self):
        exe=Path("/build/native_dense_parity")
        with patch.object(c.subprocess,"run",return_value=subprocess.CompletedProcess([],0,stdout="libgpu.so => not found\n",stderr="")):
            self.assertIsNone(c.linked_dependencies(exe,{},"cuda"))
        with patch.object(c.subprocess,"run",side_effect=AssertionError("relative loader paths unsafe")):
            self.assertIsNone(c.linked_dependencies(exe,{"LD_LIBRARY_PATH":"relative"},"cuda"))

    def test_untrusted_cache_directory_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"unsafe";root.mkdir(mode=0o755)
            with self.assertRaises(ValueError): c.ReceiptStore(root)

if __name__=="__main__":
    unittest.main()
