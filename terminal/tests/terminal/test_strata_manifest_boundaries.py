"""Read-only STRATA preview must bind the exact manifest and bound zstd parsing."""
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

from strata_control import strata_manifest as M
from tests.terminal.strata_fixtures import synthetic_strata, zstd_stored_frame

class RawFrame(unittest.TestCase):
    def test_raw_truncation_and_declared_size_mismatch(self):
        good=zstd_stored_frame(b'{"arch":"inkling2_loop"}')
        for bad in (good[:-1],good[:5]+struct.pack("<I",200)+good[9:],
                    good[:5]+struct.pack("<I",1)+good[9:]):
            with self.subTest(bad=bad[:12]),self.assertRaises(ValueError):
                M._raw_frame(bad)

    def test_rle_without_payload_and_reserved_block_fail(self):
        # Single-segment descriptor A0 (4-byte content size).
        header=struct.pack("<IBI",0xFD2FB528,0xA0,3)
        for bad in (header+struct.pack("<I",1|(1<<1)|(3<<3))[:3],
                    header+struct.pack("<I",1|(3<<1)|(3<<3))[:3]+b"abc"):
            with self.assertRaises(ValueError):
                M._raw_frame(bad)

    def test_corrupt_trailing_bytes_cannot_hide_a_second_manifest(self):
        frame=zstd_stored_frame(b"{}")
        padding=struct.pack("<II",0x184D2A50,5)+b"abcde"
        self.assertEqual(M._raw_frame(frame+padding),b"{}")
        for tail in (b"x",zstd_stored_frame(b"other"),padding[:-1]):
            with self.assertRaises(ValueError):
                M._raw_frame(frame+tail)

    def test_declared_output_bound_checked_before_unrecognized_compression(self):
        header=struct.pack("<IBI",0xFD2FB528,0xA0,1000)
        frame=header+struct.pack("<I",1|(2<<1)|(1<<3))[:3]+b"x"
        with mock.patch.object(M,"MAX_MANIFEST",64),self.assertRaises(ValueError):
            M._decompress(frame)

    def test_budget_policy_can_raise_for_valid_unknown_size_manifest(self):
        data = b'{"arch":"unknown_future"}'
        frame = bytearray(b"\x28\xb5\x2f\xfd\x00\x38")
        def block(last,kind,size):
            return struct.pack("<I",int(last)|(kind<<1)|(size<<3))[:3]
        frame += block(False,0,len(data)) + data
        for i in range(16):
            frame += block(i == 15,1,128<<10) + b" "
        with mock.patch.dict(os.environ,{"STRATA_MANIFEST_MAX_MIB":"1"}):
            with self.assertRaisesRegex(ValueError,r"1048576.*STRATA_MANIFEST_MAX_MIB"):
                M._decompress(frame)
        with mock.patch.dict(os.environ,{"STRATA_MANIFEST_MAX_MIB":"4"}):
            self.assertEqual(M._decompress(frame),data + b" "*(2<<20))
        with mock.patch.dict(os.environ,{"STRATA_MANIFEST_MAX_MIB":"invalid"}):
            self.assertEqual(M._manifest_limit(),M.MAX_MANIFEST)

    def test_real_compressed_and_checksummed_frames_keep_exact_data(self):
        try:
            import zstandard as z
        except ImportError:
            self.skipTest("optional Zstd module not installed")
        data=(b"deep shared manifest " * 12000)
        for size in (False,True):
            for checksum in (False,True):
                frame=z.ZstdCompressor(write_content_size=size,write_checksum=checksum).compress(data)
                with self.subTest(size=size,checksum=checksum):
                    self.assertEqual(M._decompress(frame),data)
                    self.assertEqual(M._decompress(frame+struct.pack("<II",0x184D2A50,0)),data)
                    with self.assertRaises(ValueError):
                        M._decompress(frame[:-1])
                    if checksum:
                        broken=bytearray(frame);broken[-1]^=1
                        with self.assertRaises(Exception):
                            M._decompress(bytes(broken))

class ManifestBinding(unittest.TestCase):
    def test_header_from_old_inode_cannot_read_new_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"m.strata";q=Path(d)/"other"
            p.write_bytes(synthetic_strata({"arch":"inkling2_loop"}))
            head=M.read_header(p)
            q.write_bytes(synthetic_strata({"arch":"hy4flash"}))
            os.replace(q,p)
            with self.assertRaisesRegex(ValueError,"changed"):
                M.read_manifest(p,head)

    def test_supplied_header_offset_is_not_authority(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"m.strata"
            p.write_bytes(synthetic_strata({"arch":"inkling2_loop"}))
            head=M.read_header(p)
            altered={**head,"section0":(0,64)}
            with self.assertRaisesRegex(ValueError,"header|section"):
                M.read_manifest(p,altered)

    def test_tokenizer_manifest_reader_reuses_strict_decompression_and_json(self):
        from tools import inkling_tokenizer
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"m.strata"
            raw=bytearray(synthetic_strata())
            off,length=struct.unpack_from("<QQ",raw,0x10)
            frame=zstd_stored_frame(b'{"arch":"hy4flash","arch":"inkling2_loop"}')
            struct.pack_into("<Q",raw,0x18,len(frame))
            raw[off:off+len(frame)]=frame
            p.write_bytes(raw)
            with self.assertRaisesRegex(ValueError,"JSON"):
                inkling_tokenizer.read_manifest(p)

    def test_duplicate_manifest_keys_are_not_a_family_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"m.strata"
            p.write_bytes(synthetic_strata())
            head=M.read_header(p)
            with mock.patch.object(M,"_decompress",return_value=b'{"arch":"hy4flash","arch":"inkling2_loop"}'):
                with self.assertRaisesRegex(ValueError,"JSON"):
                    M.read_manifest(p,head)

    @unittest.skipUnless(os.name=="posix","helper shell script")
    def test_engine_info_output_is_bounded_before_child_exits(self):
        import sys,time
        with tempfile.TemporaryDirectory() as d:
            exe=Path(d)/"engine"
            exe.write_text(f"#!{sys.executable}\nimport os,time\nos.write(1,b'x'*(2<<20))\ntime.sleep(20)\n")
            exe.chmod(0o700)
            start=time.monotonic()
            self.assertIsNone(M._run_info(exe,Path(d)/"model.strata",timeout=4))
            self.assertLess(time.monotonic()-start,3)

    def test_family_is_never_inferred_from_nonstring_or_conflicting_fields(self):
        for invalid in ({"arch":{"nested":"hy4flash"}},
                        {"arch":"hy4flash","config":{"model_type":"inkling2_loop"}},
                        {"config":{"architectures":[{"class":"inkling"}]}}):
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                M.family_of_manifest(invalid)
        self.assertEqual(M.family_of_manifest({"arch":"Qwen3.6","config":{"architectures":["QwenModel"]}}),None)
        self.assertEqual(M.family_of_manifest({"arch":"HY4Flash","config":{"model_type":"hy_v4"}}),"hy4-flash")

    def test_import_manifest_cannot_switch_source_after_magic_probe(self):
        from strata_control import models
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"m.strata";q=Path(d)/"replacement"
            p.write_bytes(synthetic_strata({"arch":"inkling2_loop"}))
            q.write_bytes(synthetic_strata({"arch":"hy4flash"}))
            original=M.inspect
            def replace_after(path):
                result=original(path)
                os.replace(q,p)
                return result
            with mock.patch.object(M,"inspect",side_effect=replace_after):
                plan=models.plan_import(str(p))
            self.assertTrue(plan["issues"])
            self.assertIsNone(plan["candidate_selection"])

    def test_info_ambiguous_keys_or_multiple_arch_lines_are_not_receipts(self):
        for text in ("arch=hy4flash arch=inkling2_loop\n",
                     "arch=inkling2_loop\narch=hy4flash\n"):
            self.assertEqual(M.parse_info(text),{})
        self.assertEqual(M.parse_info("log\narch=hy4flash layers=42\n"),{"arch":"hy4flash","layers":"42"})

if __name__=="__main__": unittest.main()
