"""Host-only contract tests for the model-free CUDA link calibration."""
from __future__ import annotations
import contextlib
import ctypes
import itertools
import json
from pathlib import Path
import tempfile
import unittest

from tools import gen3_cuda_link_probe as p


class FakeCuda:
    """Explicit synchronous CPU mock, not measured PCIe."""
    def __init__(self, fail_direction=None):
        self.allocs = {}
        self.resources = 0
        self.calls = []
        self.fail_direction = fail_direction
        self.copy_count = itertools.count()

    @contextlib.contextmanager
    def buf(self, n):
        b = ctypes.create_string_buffer(n)
        ptr = ctypes.addressof(b)
        self.allocs[ptr] = b
        self.resources += 1
        try:
            yield ptr
        finally:
            del self.allocs[ptr]
            self.resources -= 1

    def host(self,n): return self.buf(n)
    def device(self,n): return self.buf(n)

    @contextlib.contextmanager
    def stream(self):
        self.resources += 1
        s=object()
        try: yield s
        finally:
            self.sync(s)
            self.resources-=1

    @contextlib.contextmanager
    def event(self):
        self.resources+=1
        try: yield []
        finally: self.resources-=1

    def copy(self,kind,dst,src,n,stream):
        assert dst!=src and dst in self.allocs and src in self.allocs
        assert n<=len(self.allocs[dst]) and n<=len(self.allocs[src])
        self.calls.append((kind,dst,src,n,stream))
        index=next(self.copy_count)
        # First H2D initializes the independent D2H source, subsequent
        # direction-specific failure must be detected by the byte witness.
        if index and kind==self.fail_direction:
            return
        ctypes.memmove(dst,src,n)
    def h2d(self,dst,src,n,stream): self.copy("h2d",dst,src,n,stream)
    def d2h(self,dst,src,n,stream): self.copy("d2h",dst,src,n,stream)
    def sync(self,stream): self.calls.append(("sync",stream))
    def record(self,e,stream): e[:]=[len(self.calls),stream]
    def elapsed_ms(self,a,b):
        assert a[1] is b[1]
        return max(0.001,(b[0]-a[0])*0.001)


class Gen3Probe(unittest.TestCase):
    def test_model_free_exact_data_and_direction_independence(self):
        d=FakeCuda()
        clock=itertools.count(0,100000).__next__
        rows,prof=p.calibrate(d,[64,1024,4096],3,batch_bytes=4096,clock=clock)
        self.assertEqual(len(rows),9)
        self.assertEqual(prof["transport"],"pinned_host_cuda")
        self.assertEqual(prof["fenced_bytes"],64)
        for r in rows:
            self.assertGreater(r["wall_gbps"],0)
            self.assertEqual(r["h2d_event_gbps"] is not None,r["direction"]!="d2h")
            self.assertEqual(r["d2h_event_gbps"] is not None,r["direction"]!="h2d")
        self.assertEqual(d.resources,0)
        self.assertFalse(d.allocs)
        # Timed duplex uses distinct source/destination allocations and streams.
        copies=[c for c in d.calls if c[0] in ("h2d","d2h")]
        self.assertTrue(any(a[0]=="h2d" and b[0]=="d2h" and a[4] is not b[4]
                            and len({a[1],a[2],b[1],b[2]})==4
                            for a,b in zip(copies,copies[1:])))

    def test_noop_transfer_fails_witness_and_releases_allocations(self):
        for kind in ("h2d","d2h"):
            with self.subTest(kind=kind):
                d=FakeCuda(kind)
                with self.assertRaisesRegex(p.ProbeError,"verification mismatch"):
                    p.calibrate(d,[64],1,batch_bytes=128,clock=itertools.count(0,100000).__next__)
                self.assertEqual(d.resources,0)
                self.assertFalse(d.allocs)

    def test_identity_never_picks_arbitrary_ordinal(self):
        a={"ordinal":0,"pci_bdf":"0000:03:00.0"}
        b={"ordinal":1,"pci_bdf":"0000:11:00.0"}
        self.assertEqual(p.select_device([a],None),a)
        self.assertEqual(p.select_device([a,b],"1"),b)
        self.assertEqual(p.select_device([a,b],"0000:03:00.0"),a)
        for ds,selector in (([a,b],None),([a,b],"7"),([],None)):
            with self.assertRaises(p.ProbeError):
                p.select_device(ds,selector)

    def test_link_snapshot_keeps_bridge_and_unknown_states(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); devices=root/"devices"; devices.mkdir()
            bridge=root/"0000:01:00.0"; bridge.mkdir()
            gpu=bridge/"0000:02:00.0"; gpu.mkdir()
            (gpu/"current_link_speed").write_text("8.0 GT/s PCIe")
            (gpu/"current_link_width").write_text("4")
            (bridge/"current_link_width").write_text("4")
            (devices/gpu.name).symlink_to(gpu)
            x=p.link_snapshot(gpu.name,devices)
            self.assertEqual(x[0]["speed"],"8.0 GT/s PCIe")
            self.assertEqual(x[0]["width"],"4")
            self.assertEqual(x[1],{"bdf":bridge.name,"speed":None,"width":"4"})
            self.assertEqual(p.link_snapshot("not-bdf",devices),[])

    def test_actual_swap_counts_and_missing_data(self):
        with tempfile.TemporaryDirectory() as td:
            mem,vm=Path(td)/"mem",Path(td)/"vm"
            mem.write_text("SwapTotal:     1024 kB\nSwapFree:     1024 kB\n")
            vm.write_text("pswpin 10\npswpout 30\n")
            self.assertEqual(p.swap_snapshot(mem,vm),{"used_kib":0,"pswpin":10,"pswpout":30})
            mem.write_text("SwapTotal:     1024 kB\nSwapFree:     900 kB\n")
            self.assertEqual(p.swap_snapshot(mem,vm)["used_kib"],124)
            vm.write_text("pswpin 1\n")
            self.assertIsNone(p.swap_snapshot(mem,vm))

    def test_profile_is_explicit_directional_and_device_bound(self):
        dev = "0000:03:00.0"
        report = {"schema_version":1, "qualified":True, "zero_swap_passed":True,
                  "identity":{"pci_bdf":dev},
                  "profile":{"transport":"pinned_host_cuda", "h2d_gbps":3.19, "d2h_gbps":3.38,
                             "h2d_fenced_us":8, "d2h_fenced_us":11,"fenced_bytes":4096}}
        opts = p.profile_env(report,[dev])
        self.assertEqual(opts, {"STRATA_KFD_HETERO_GEN3_COST":"1",
                               "STRATA_KFD_HETERO_NV_H2D_GBS":"3.19",
                               "STRATA_KFD_HETERO_NV_D2H_GBS":"3.38",
                               "STRATA_KFD_HETERO_NV_H2D_US":repr(8-4096/3.19/1000),
                               "STRATA_KFD_HETERO_NV_D2H_US":repr(11-4096/3.38/1000)})
        for d in ("h2d","d2h"):
            rate=report["profile"][d+"_gbps"]
            overhead=float(opts["STRATA_KFD_HETERO_NV_"+d.upper()+"_US"])
            self.assertAlmostEqual(overhead+4096/rate/1000,report["profile"][d+"_fenced_us"])
        noisy={**report, "profile":{**report["profile"],"h2d_fenced_us":0.1}}
        self.assertEqual(p.profile_env(noisy,[dev])["STRATA_KFD_HETERO_NV_H2D_US"],"0.0")
        for n in (None,False,0,-1,1.5,2**64):
            with self.assertRaises(ValueError):
                p.profile_env({**report,"profile":{**report["profile"],"fenced_bytes":n}},[dev])
        for ids in ([],[dev, "0000:04:00.0"],["0000:04:00.0"]):
            with self.assertRaises(ValueError): p.profile_env(report,ids)
        for value in (0,-1,True,None,float("inf"),float("nan")):
            with self.assertRaises(ValueError):
                p.profile_env({**report,"profile":{**report["profile"],"h2d_gbps":value}},[dev])
        with self.assertRaises(ValueError):
            p.profile_env({**report,"zero_swap_passed":False},[dev])

    def test_atomic_json_and_nonfinite_failure(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/"result.json"
            p.write_report(f,{"qualified":True})
            with self.assertRaises(ValueError):
                p.write_report(f,{"wrong":float("nan")})
            self.assertEqual(json.loads(f.read_text()),{"qualified":True})


if __name__=="__main__":
    unittest.main()
