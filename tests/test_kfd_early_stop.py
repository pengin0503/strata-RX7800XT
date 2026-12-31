"""A failed flushed batch row must prevent later real board work."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from tools import kfd_unified_bench as kfd


class EarlyStop(unittest.TestCase):
    def test_incremental_guard_handles_split_utf8_and_newline(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"result"
            case={"id":"a","prefill_tok":1,"prefill_ms":10,"prefill_tok_s":100,
                  "decode_tok":1,"decode_ms":10,"decode_tok_s":100,"output_text":"日本"}
            guard=kfd.BatchEarlyGuard(path,[{"id":"a","max_tokens":2}],{},None)
            data=json.dumps(case,ensure_ascii=False).encode()+b"\n"
            path.write_bytes(data[:-2])
            guard.check()
            self.assertEqual(guard.seen,0)
            with path.open("ab") as f: f.write(data[-2:])
            guard.check(final=True)
            self.assertEqual(guard.seen,1)

    def test_guard_refuses_first_wrong_hash_before_second_case(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"result"
            marker=Path(d)/"second"
            row={"id":"a","prefill_tok":1,"prefill_ms":10,"prefill_tok_s":100,
                  "decode_tok":1,"decode_ms":10,"decode_tok_s":100,"output_text":"wrong"}
            payload=json.dumps(row)+"\n"
            child=f"from pathlib import Path; import time; Path({str(path)!r}).write_text({payload!r}); time.sleep(3); Path({str(marker)!r}).touch()"
            guard=kfd.BatchEarlyGuard(path,[{"id":"a","max_tokens":2},{"id":"b","max_tokens":2}],{},{"a":"0"*64,"b":"1"*64})
            with patch.object(kfd,"read_drm_bytes",return_value=100*1024**2), \
                 patch.object(kfd,"read_pswp",return_value={"pswpin":0,"pswpout":0}), \
                 patch.object(kfd.placement,"zero_swap_used",return_value=True), \
                 patch.object(kfd,"read_amd_power_w",return_value=100.):
                with self.assertRaisesRegex(RuntimeError,"output hash"):
                    kfd.run_with_telemetry([sys.executable,"-c",child],{}, "card1",guard=guard,max_vram_mib=200.)
            self.assertFalse(marker.exists())

    def test_existing_swap_is_rejected_before_spawn(self):
        with patch.object(kfd.placement,"zero_swap_used",return_value=False), patch.object(kfd.subprocess,"Popen") as spawn:
            with self.assertRaisesRegex(RuntimeError,"swap"):
                kfd.run_with_telemetry(["unused"],{}, "card1",max_vram_mib=200.)
            spawn.assert_not_called()

    def test_vram_sensor_missing_rejects_before_spawn(self):
        def read(card, name):
            return 200*1024**2 if name == "mem_info_vram_total" else -1
        with patch.object(kfd,"read_drm_bytes",side_effect=read), \
             patch.object(kfd,"read_pswp",return_value={"pswpin":0,"pswpout":0}), \
             patch.object(kfd.placement,"zero_swap_used",return_value=True), \
             patch.object(kfd.subprocess,"Popen") as spawn:
            with self.assertRaisesRegex(RuntimeError,"VRAM telemetry"):
                kfd.run_with_telemetry(["unused"],{}, "card1",max_vram_mib=200.)
            spawn.assert_not_called()

    def test_vram_sensor_loss_during_run_stops_child(self):
        with tempfile.TemporaryDirectory() as d:
            marker=Path(d)/"continued"
            child=f"from pathlib import Path; import time; time.sleep(3); Path({str(marker)!r}).touch()"
            used_reads=0
            def read(card,name):
                nonlocal used_reads
                if name=="mem_info_vram_used":
                    used_reads+=1
                    return 100*1024**2 if used_reads<=1 else -1
                return 200*1024**2
            with patch.object(kfd,"read_drm_bytes",side_effect=read), \
                 patch.object(kfd,"read_pswp",return_value={"pswpin":0,"pswpout":0}), \
                 patch.object(kfd.placement,"zero_swap_used",return_value=True), \
                 patch.object(kfd,"read_amd_power_w",return_value=100.):
                with self.assertRaisesRegex(RuntimeError,"VRAM telemetry"):
                    kfd.run_with_telemetry([sys.executable,"-c",child],{}, "card1",max_vram_mib=200.)
            self.assertFalse(marker.exists())

    def test_invalid_order_or_missing_final_newline(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"result"
            for data in (b'{"id":"b"}\n',b'{"id":"a"}'):
                p.write_bytes(data)
                g=kfd.BatchEarlyGuard(p,[{"id":"a","max_tokens":2}],{},None)
                with self.assertRaises(ValueError): g.check(final=True)

if __name__=="__main__":
    unittest.main()
