"""Strict opt-in comparison uses the observations, not reported aggregate speed."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from tools import kfd_unified_bench as kfd

def report():
    h = "a"*64
    dev = dict(bdf="0000:01:00.0", vendor="0x1002", device="0x747e",
               driver="amdgpu", bridges=[], speed="16.0 GT/s PCIe", width=16)
    nv = dict(bdf="0000:06:00.0", vendor="0x10de", device="0x2504",
              driver="nvidia", bridges=[], speed="8.0 GT/s PCIe", width=4)
    r = dict(id="1", finish_reason="length", prefill_tok=4, prefill_ms=10, prefill_tok_s=400,
             decode_tok=4, decode_ms=50, decode_tok_s=80, output_sha256=h,
             peak_vram_mib=100, swap_delta=0)
    return dict(placement_context=dict(amd=dev,nvidia=[nv],kernel="Linux-test",env_sha256=h,
                                       flags=["--ctx","1024"],nv_driver="test"),
          workload_sha256=h, hashes=dict(model=h,draft_model=h,binary=h,hsaco={"x.hsaco":h}),
          zero_swap_at_bounds=True, artifact_set_stable=True, execution_mode="single_load", gpu2="off",
          gates=dict(swap_ok=True,vram_ok=True,timings_ok=True,needle_ok=True),
          fixed=[r], chat=[dict(r,id="2")], needle=[dict(r,id="3",needle_ok=True)], wrap=[])

class PlacementScreen(unittest.TestCase):
    def test_rates_recomputed_and_distinct_from_promotion(self):
        a,b=report(),report()
        b.update(gpu2="cuda",gpu2_plans={"batch":"cuda 22/78 FP16"})
        for r in b['fixed']+b['chat']+b['needle']:
            r.update(decode_ms=25,decode_tok_s=160,peak_nv_vram_mib=500)
        b['fixed_aggregate']={"decode_summed_tok_s":9999}
        d=kfd.matched_placement_screen(a,b)
        self.assertTrue(d["comparable"])
        self.assertEqual(d["rates"]["fixed"]["decode"]["candidate_over_baseline"],2.0)
        self.assertFalse(d["release_gate_eligible"])

    def test_missing_or_changed_evidence_produces_no_speed_ratio(self):
        mutations=[
            lambda b: b['placement_context']['nvidia'][0].update(width=2),
            lambda b: b['placement_context']['amd'].update(driver=""),
            lambda b: b.pop("placement_context"),
            lambda b: b["placement_context"].update(flags=[]),
            lambda b: b.update(execution_mode="isolated"),
            lambda b: b.update(gpu2="cuda",gpu2_plans={"batch":"off"}),
            lambda b: b["fixed"][0].update(decode_tok=1),
            lambda b: b["fixed"][0].update(output_sha256=None),
            lambda b: b["hashes"].update(hsaco={}),
            lambda b: b.update(zero_swap_at_bounds=False),
            lambda b: b["needle"][0].pop("needle_ok"),
            lambda b: b['gates'].update(swap_ok=False),
            lambda b: b.update(artifact_set_stable=False),
            lambda b: b['chat'][0].update(prefill_ms=float("nan")),
        ]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                a,b=report(),report(); mutate(b)
                d=kfd.matched_placement_screen(a,b)
                self.assertFalse(d["comparable"])
                self.assertIsNone(d["rates"])

    def test_endpoint_bridge_and_driver_are_read_from_actual_sysfs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            bridge=root/"0000:00:01.0"
            amd=bridge/"0000:01:00.0"
            nv=root/"0000:06:00.0"
            for path,width,speed in ((bridge,4,"8.0"),(amd,16,"16.0"),(nv,4,"8.0")):
                path.mkdir(parents=True)
                (path/"current_link_width").write_text(str(width))
                (path/"current_link_speed").write_text(speed+" GT/s PCIe")
            for path,vendor,driver,device in ((amd,"0x1002","amdgpu","0x747e"),(nv,"0x10de","nvidia","0x2504")):
                (path/"vendor").write_text(vendor)
                (path/"class").write_text("0x030000")
                (path/"device").write_text(device)
                driver_path=root/"drivers"/driver
                driver_path.mkdir(parents=True)
                (path/"driver").symlink_to(driver_path)
            (root/"drm"/"card1").mkdir(parents=True)
            (root/"drm"/"card1"/"device").symlink_to(amd)
            (root/"pci").mkdir()
            (root/"pci"/nv.name).symlink_to(nv)
            hw=kfd.placement.placement_context("card1",["A"],{"STRATA_F":"1"},drm=root/"drm",pci=root/"pci")
            self.assertEqual(hw["amd"]["bdf"],amd.name)
            self.assertEqual(hw["amd"]["bridges"][0]["width"],4)
            self.assertEqual(hw["nvidia"][0]["driver"],"nvidia")
            self.assertNotIn("STRATA_F",str(hw))
            mem=root/"meminfo"
            self.assertFalse(kfd.placement.zero_swap_used(mem))
            mem.write_text("SwapFree: 1 kB\nSwapTotal: 2 kB\n")
            self.assertFalse(kfd.placement.zero_swap_used(mem))
            mem.write_text("SwapFree: 2 kB\nSwapTotal: 2 kB\n")
            self.assertTrue(kfd.placement.zero_swap_used(mem))

    def test_cli_refuses_unusable_reports_without_emitting_percentages(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'report'; f.write_text(json.dumps(report()|dict(artifact_set_stable=False)))
            with patch.object(sys,'argv',['bench','--compare-ab',str(f),str(f),'--require-matched-speed']):
                self.assertEqual(kfd.main(),1)
