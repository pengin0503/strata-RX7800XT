"""Only identical successful model-free fixture receipts can be reused."""
import os
import sys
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

    def test_identity_template_matches_previous_canonical_key_and_reuses_common_state(self):
        import hashlib,json
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);exe=root/"fixture";exe.write_bytes(b"fixture")
            lib=root/"lib";lib.mkdir();dep=lib/"dep.so";dep.write_bytes(b"dependency")
            env={"A":"value","LD_LIBRARY_PATH":str(lib)}
            template=c.identity_template(exe,env,root,"hip","GPU","boot",[dep])
            for args in ([str(exe),"--shape=32x4"],[str(exe),"--shape=64x7"]):
                proof=template.make(args)
                old=dict(version=2,argv=args,env=env,cwd=str(root),backend="hip",gpu="GPU",boot="boot",
                         files=[(str(p),f.sha256) for p,f in proof.files],
                         loader=[(str(p),stamp) for p,stamp in proof.watched])
                self.assertEqual(proof.key,hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest())
                self.assertTrue(proof.current())
            dep.write_bytes(b"mutated")
            self.assertFalse(template.make([str(exe)]).current())

    def test_batched_readelf_preserves_per_file_origin(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=root/"a"/"kernel";b=root/"b"/"lib.so"
            out=f"\nFile: {a}\n0x00 (RUNPATH) Library runpath: [$ORIGIN/first]\nFile: {b}\n0x00 (RPATH) Library rpath: [${{ORIGIN}}/second]\n"
            with patch.object(c.subprocess,"run",return_value=subprocess.CompletedProcess([],0,stdout=out,stderr="")) as run:
                self.assertEqual(c._elf_search_dirs([a,b],{}),{a.parent/"first",b.parent/"second"})
                self.assertEqual(run.call_count,1)

    def test_receipt_hardlink_and_replaced_private_directory_are_not_trusted(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cache=c.ReceiptStore(root/"receipts");k="a"*64
            cache.save(k,"valid")
            os.link(cache.path(k),root/"alias")
            self.assertIsNone(cache.find(k,lambda _:True))
            (root/"alias").unlink()
            self.assertIsNotNone(cache.find(k,lambda _:True))
            cache.root.rename(root/"old")
            cache.root.mkdir(mode=0o700)
            c.ReceiptStore(cache.root).save(k,"replacement")
            self.assertIsNone(cache.find(k,lambda _:True))

    def test_loader_search_directory_change_invalidates_proof(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);exe=root/"fixture";exe.write_bytes(b"binary")
            dep_dir=root/"lib";dep_dir.mkdir();dep=dep_dir/"lib.so";dep.write_bytes(b"driver")
            search=root/"shadow";search.mkdir()
            def proof():
                return c.identity(exe,[str(exe)],{"LD_LIBRARY_PATH":str(search)},root,"hip","gpu","boot",[dep])
            a=proof()
            (search/"lib.so").write_bytes(b"shadowed")
            self.assertFalse(a.current())
            self.assertNotEqual(a.key,proof().key)
            b=proof()
            (dep_dir/"libcuda.so").write_bytes(b"new candidate")
            self.assertFalse(b.current())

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

    def test_fifo_and_ambiguous_receipt_json_are_never_reused(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cache=c.ReceiptStore(root/"receipts");key="a"*64
            fifo=cache.path(key);os.mkfifo(fifo)
            code="from tools.synthetic_receipt_cache import ReceiptStore; import sys; assert ReceiptStore(sys.argv[1]).find(sys.argv[2],lambda _:True) is None"
            subprocess.run([sys.executable,"-c",code,str(cache.root),key],timeout=4,check=True)
            fifo.unlink()
            fifo.write_text('{"version":1,"key":"'+key+'","created_utc":"2026-01-01T00:00:00+00:00","stdout":"first","stdout":"forged"}')
            fifo.chmod(0o600)
            self.assertIsNone(cache.find(key,lambda _:True))
            fifo.write_text('{"version":1,"key":"'+key+'","created_utc":"not-a-date","stdout":"forged"}')
            self.assertIsNone(cache.find(key,lambda _:True))

    def test_execution_uses_cached_evidence_without_fabricating_board_time(self):
        step={"argv":[],"env":{}}
        good="synthetic q4_0 /q8_0 blob 123 cpu rel 1e-2 gpu rel 1e-2 cpu-gpu 0 ok\nnative_expert_parity: 0 failures\n"
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            exe=root/"native_expert_parity";exe.write_bytes(b"fixture");exe.chmod(0o700)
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

    def test_overlapping_exact_shapes_reuse_cases_and_batch_only_misses(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            exe=root/"native_dense_parity";exe.write_bytes(b"v2");exe.chmod(0o700)
            dep=root/"driver";dep.write_bytes(b"first")
            fmt="Q4_1"
            def reply(argv, **kwargs):
                shape_args=argv[2:]
                rows=[]
                for arg in shape_args:
                    k,n=map(int,arg.removeprefix("--shape=").split("x"))
                    seed=plan.dense_case_seed(3,k,n)
                    rows.append(f"{fmt} n_in {k} n_out {n} example ok")
                    rows.append(f"[STRATA FIXTURE] dense-v2 format={fmt} k={k} n={n} seed={seed}")
                rows.append(f"native_dense_parity: {len(shape_args)} cases, 0 failures")
                return subprocess.CompletedProcess(argv,0,stdout="\n".join(rows)+"\n",stderr="")
            with patch("tools.strata_mixed_native_config.gpu_pair",return_value=("AMD","NV","BDF")), \
                 patch("tools.kfd_placement_screen.zero_swap_used",return_value=True), \
                 patch("tools.kfd_unified_bench.read_pswp",return_value={"pswpin":0,"pswpout":0}), \
                 patch.object(plan,"validate_backend"), patch.object(c,"boot_identity",return_value="boot"), \
                 patch.object(c,"linked_dependencies",return_value=[dep]), \
                 patch.object(plan.subprocess,"run",side_effect=reply) as run:
                def execute(shapes):
                    step=dict(argv=[str(exe),"--only="+fmt,*["--shape="+s for s in shapes]],env={})
                    data=dict(fixture_commands=[step])
                    self.assertEqual(plan.execute_steps(data,root,"hip","AMD","NV",60,root/"cache"),0)
                    return data["results"]
                first=execute(["1024x64","1024x65"])
                self.assertEqual(run.call_count,1)
                self.assertTrue(first[0]["executed_this_run"])
                second=execute(["1024x65","1024x66","1024x64"])
                self.assertEqual(run.call_count,2)
                self.assertEqual(run.call_args.args[0][2:],["--shape=1024x66"])
                self.assertEqual(sum(r["executed_this_run"] is False for r in second),2)
                self.assertEqual(len(second),3)
                third=execute(["1024x66","1024x65"])
                self.assertEqual(run.call_count,2)
                self.assertEqual(len(third),2)
                self.assertTrue(all(r["wall_s"] is None for r in third))
                dep.write_bytes(b"changed")
                fourth=execute(["1024x65","1024x66"])
                self.assertEqual(run.call_count,3)
                self.assertEqual(len(fourth),1)
                self.assertTrue(fourth[0]["executed_this_run"])

    def test_case_receipt_requires_v2_stable_seed_and_complete_batch(self):
        fmt="Q4_1";k,n=1024,65;seed=plan.dense_case_seed(3,k,n)
        log=f"{fmt} n_in {k} n_out {n} example ok\n[STRATA FIXTURE] dense-v2 format={fmt} k={k} n={n} seed={seed}\nnative_dense_parity: 1 cases, 0 failures\n"
        self.assertEqual(plan.dense_case_receipts(fmt,log),{(k,n)})
        self.assertIsNone(plan.dense_case_receipts(fmt,log.replace(f"seed={seed}",f"seed={seed+1}")))
        self.assertIsNone(plan.dense_case_receipts(fmt,log.replace("1 cases","2 cases")))
        self.assertIsNone(plan.dense_case_receipts(fmt,log.splitlines()[0]+"\nnative_dense_parity: 1 cases, 0 failures\n"))
        self.assertIsNone(plan.dense_case_receipts(fmt,log+log))
        self.assertIsNone(plan.dense_case_receipts(fmt,log.replace("example ok","example FAIL")))

    def test_between_fixture_swap_does_not_reset_zero_swap_baseline(self):
        good="synthetic q4_0 /q8_0 blob 123 cpu rel 1e-2 gpu rel 1e-2 cpu-gpu 0 ok\nnative_expert_parity: 0 failures\n"
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);exe=root/"native_expert_parity";exe.write_bytes(b"binary");exe.chmod(0o700)
            step=dict(argv=[str(exe),"--synthetic","q4_0/q8_0"],env={})
            data=dict(fixture_commands=[step,step])
            calls=0
            def swap():
                nonlocal calls
                calls+=1
                return {"pswpin":0,"pswpout":int(calls>=5)}
            with patch.object(plan,"verify_fixture_devices",return_value=("AMD",None)), \
                 patch.object(plan,"validate_backend"),patch("tools.kfd_placement_screen.zero_swap_used",return_value=True), \
                 patch("tools.kfd_unified_bench.read_pswp",side_effect=swap), \
                 patch.object(plan.subprocess,"run",return_value=subprocess.CompletedProcess([],0,stdout=good,stderr="")) as run:
                self.assertEqual(plan.execute_steps(data,root,"hip","AMD",None,60),1)
                self.assertLessEqual(run.call_count,1)
                self.assertTrue(all(not r["synthetic_receipt_ok"] for r in data["results"]))

    def test_final_physical_device_change_does_not_publish_receipt(self):
        good="synthetic q4_0 /q8_0 blob 123 cpu rel 1e-2 gpu rel 1e-2 cpu-gpu 0 ok\nnative_expert_parity: 0 failures\n"
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);exe=root/"native_expert_parity";exe.write_bytes(b"fixture");exe.chmod(0o700)
            dep=root/"driver";dep.write_bytes(b"driver")
            data={"fixture_commands":[{"argv":[str(exe),"--synthetic","q4_0/q8_0"],"env":{}}]}
            store=root/"cache"
            with patch.object(plan,"verify_fixture_devices",side_effect=[("AMD",None),("DIFFERENT",None)]), \
                 patch.object(plan,"validate_backend"),patch("tools.kfd_placement_screen.zero_swap_used",return_value=True), \
                 patch("tools.kfd_unified_bench.read_pswp",return_value={"pswpin":0,"pswpout":0}), \
                 patch.object(c,"boot_identity",return_value="boot"),patch.object(c,"linked_dependencies",return_value=[dep]), \
                 patch.object(plan.subprocess,"run",return_value=subprocess.CompletedProcess([],0,stdout=good,stderr="")):
                self.assertEqual(plan.execute_steps(data,root,"hip","AMD",None,60,store),1)
            self.assertFalse(data["results"][0]["synthetic_receipt_ok"])
            self.assertFalse(list(store.glob("*.json")))

    def test_missing_later_executable_abort_before_first_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);exe=root/"native_expert_parity";exe.write_bytes(b"binary");exe.chmod(0o700)
            data=dict(fixture_commands=[dict(argv=[str(exe),"--synthetic","q4_0/q8_0"],env={}),
                                      dict(argv=[str(root/"native_dense_parity"),"--only=Q4_1"],env={})])
            with patch.object(plan,"verify_fixture_devices",return_value=("AMD",None)), \
                 patch.object(plan,"validate_backend"),patch("tools.kfd_placement_screen.zero_swap_used",return_value=True), \
                 patch("tools.kfd_unified_bench.read_pswp",return_value={"pswpin":0,"pswpout":0}), \
                 patch.object(plan.subprocess,"run") as run:
                with self.assertRaises((OSError,ValueError)):
                    plan.execute_steps(data,root,"hip","AMD",None,60)
                run.assert_not_called()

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
