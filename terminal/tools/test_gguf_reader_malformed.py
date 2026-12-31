"""A malformed GGUF header is refused with a ValueError that names the file, never a KeyError, OverflowError
or struct.error (#1919). Tensor-size support and setup compatibility policy are unchanged.
Over minimal GGUF v3 files written here (no download, no model, no GPU).

    python -m unittest tools.test_gguf_reader_malformed
"""
from __future__ import annotations

import contextlib
import io
import struct
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import setup as S  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402


class Stop(Exception):
    """setup.fail(), caught instead of exiting."""


def gstr(s: bytes) -> bytes:
    return struct.pack("<Q", len(s)) + s


def header(n_tensors: int, kv: bytes = b"", n_kv: int = 0) -> bytes:
    return struct.pack("<IIQQ", 0x46554747, 3, n_tensors, n_kv) + kv


def tensor(name: bytes, n: int, type_id: int, offset: int) -> bytes:
    return gstr(name) + struct.pack("<IQIQ", 1, n, type_id, offset)


def pad(b: bytes, data: int) -> bytes:
    return b + bytes(-len(b) % 32 + data)


class MalformedHeader(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "m-00001-of-00002.gguf"

    def tearDown(self):
        self.tmp.cleanup()

    def refused(self, raw: bytes) -> str:
        self.path.write_bytes(raw)
        with self.assertRaises(ValueError) as cm:
            GGUFFile(self.path)
        self.assertIn(self.path.name, str(cm.exception))
        return str(cm.exception)

    def test_metadata_prefix_v2_and_v3(self):
        key = b"general.architecture"
        kv = gstr(key) + struct.pack("<I", 8) + gstr(b"llama")
        for version in (2, 3):
            self.path.write_bytes(struct.pack("<IIQQ", 0x46554747, version, 0, 1) + kv)
            self.assertEqual(GGUFFile.metadata_prefix(self.path, {key.decode()}, 1024),
                             {key.decode(): "llama"})
        self.path.write_bytes(struct.pack("<IIQQ", 0x46554747, 3, 0, 100001) + kv)
        self.assertEqual(GGUFFile.metadata_prefix(self.path, {key.decode()}, 1024), {})

    def test_sequential_projection_partial_reads_and_physical_extent(self):
        class Stream:
            def __init__(self, raw):
                self.source = io.BytesIO(raw)
            def read(self, n):
                return self.source.read(min(n, 3))
        kv = gstr(b"omit") + struct.pack("<I", 8) + gstr(b"spare-data")
        raw = pad(header(1, kv, 1) + tensor(b"future", 16, 999999, 0), 1)
        self.path.write_bytes(raw)
        local = GGUFFile(self.path, keep_metadata=lambda k: False)
        g = GGUFFile(reader=Stream(raw), size=len(raw), keep_metadata=lambda k: False)
        self.assertEqual((g.tensors, g.metadata, g.minimum_payload_extent()),
                         (local.tensors, local.metadata, local.minimum_payload_extent()))
        self.assertFalse(g.minimum_payload_extent()[1])  # unknown type is still inspectable
        with self.assertRaisesRegex(ValueError, "verified local file"):
            g.current_size()
        with self.assertRaisesRegex(ValueError, "shard:.*ends early"):
            GGUFFile(reader=Stream(raw[:52]), size=len(raw), label="shard",
                     keep_metadata=lambda k: False)

    def test_unknown_metadata_value_type(self):
        self.refused(pad(header(0, gstr(b"k") + struct.pack("<I", 99), 1), 0))

    def test_unknown_array_element_type(self):
        self.refused(pad(header(0, gstr(b"k") + struct.pack("<IIQ", 9, 99, 1), 1), 0))

    def test_string_length_past_the_end(self):
        self.refused(pad(header(0, struct.pack("<Q", 2 ** 63), 1), 0))

    def test_array_count_past_the_end(self):
        self.refused(pad(header(0, gstr(b"k") + struct.pack("<IIQ", 9, 4, 2 ** 40), 1), 0))

    def test_string_array_count_past_the_end(self):
        self.refused(pad(header(0, gstr(b"k") + struct.pack("<IIQ", 9, 8, 2 ** 62), 1), 0))

    def test_tensor_count_past_the_end(self):
        self.refused(header(2 ** 40))

    def test_header_cut_mid_tensor_directory(self):
        self.refused(header(1) + tensor(b"blk.0.w", 8, 0, 0)[:-5])

    def test_header_cut_inside_the_magic(self):
        self.refused(b"GG")


class Alignment(unittest.TestCase):
    setUp = MalformedHeader.setUp
    tearDown = MalformedHeader.tearDown
    refused = MalformedHeader.refused
    def test_invalid_alignment(self):
        for alignment in (0, -8, 3):
            with self.subTest(alignment=alignment):
                kv = gstr(b"general.alignment") + struct.pack("<Ii", 5, alignment)
                self.assertIn("alignment", self.refused(pad(header(0, kv, 1), 0)))


class UnknownTensorCompatibility(unittest.TestCase):
    def test_readable_unknown_tensor_keeps_setup_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "future.gguf"
            raw = pad(header(2) + tensor(b"known", 8, 0, 0) + tensor(b"future", 64, 999, 32), 256)
            p.write_bytes(raw)
            g = GGUFFile(p)
            self.assertIsNone(g.tensors[1].expected_bytes())
            self.assertTrue(S.whole_shard(p))
            S.check_shards([p])
            self.assertEqual(p.read_bytes(), raw)

    def test_unknown_type_still_needs_a_payload_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"future.gguf"
            # Unknown geometry cannot claim a full extent, but the start
            # must lie inside the file, even for a newly released type.
            p.write_bytes(pad(header(1)+tensor(b"future",64,999,0),0))
            self.assertFalse(S.whole_shard(p))
            with self.assertRaises(SystemExit): S.check_shards([p])

    def test_whole_shard_refuses_overlap_and_bad_quantized_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"bad.gguf"
            p.write_bytes(pad(header(2)+tensor(b"a",16,0,0)+tensor(b"b",8,0,32),128))
            self.assertFalse(S.whole_shard(p))
            # Total element count fits Q4_0, but each first-axis row does not.
            entry=gstr(b"w")+struct.pack("<IQQIQ",2,16,2,2,0)
            p.write_bytes(pad(header(1)+entry,18))
            self.assertFalse(S.whole_shard(p))
            with self.assertRaises(SystemExit): S.check_shards([p])


class ReaderCompatibility(unittest.TestCase):
    setUp = MalformedHeader.setUp
    tearDown = MalformedHeader.tearDown
    refused = MalformedHeader.refused

    def test_supported_scalar_and_array_values(self):
        values = [(0, 'B', 255), (1, 'b', -7), (2, 'H', 65535), (3, 'h', -300),
                  (4, 'I', 2**31), (5, 'i', -70000), (6, 'f', 1.25), (7, '?', True),
                  (10, 'Q', 2**63), (11, 'q', -2**40), (12, 'd', 1.125)]
        kv, expected = b'', {}
        for type_id, fmt, value in values:
            for array in (False, True):
                key = f'{type_id}_{array}'
                data = struct.pack('<' + fmt, value)
                kv += gstr(key.encode()) + (struct.pack('<IIQ', 9, type_id, 1) if array
                                            else struct.pack('<I', type_id)) + data
                expected[key] = [value] if array else value
        for key, data, value in [('text', struct.pack('<I', 8) + gstr('测试'.encode()), '测试'),
                                 ('strings', struct.pack('<IIQ', 9, 8, 2) + gstr(b'') + gstr(b'x'), ['', 'x']),
                                 ('empty', struct.pack('<IIQ', 9, 4, 0), [])]:
            kv += gstr(key.encode()) + data
            expected[key] = value
        self.path.write_bytes(pad(header(1, kv, len(expected)) + tensor(b'w', 8, 0, 0), 32))
        g = GGUFFile(self.path)
        self.assertEqual(g.metadata, expected)
        self.assertEqual((g.tensors[0].name, g.tensors[0].shape, g.tensors[0].expected_bytes()), ('w', [8], 32))
        S.check_shards([self.path])

    def test_header_projection_matches_full_tensor_directory_and_kept_keys(self):
        string_array = gstr(b"tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 1024) + gstr(b"abc") * 1024
        numeric_array = gstr(b"tokenizer.ggml.types") + struct.pack("<IIQ", 9, 5, 1024) + bytes(4096)
        keep = gstr(b"general.name") + struct.pack("<I", 8) + gstr(b"Swift")
        align = gstr(b"general.alignment") + struct.pack("<II", 4, 64)
        self.path.write_bytes(header(1, string_array + numeric_array + keep + align, 4) + tensor(b"out", 8, 0, 0))
        full = GGUFFile(self.path)
        with mock.patch.object(GGUFFile, "_read", autospec=True, side_effect=GGUFFile._read) as read:
            projected = GGUFFile(self.path, keep_metadata={"general.name"}.__contains__)
        self.assertEqual(projected.metadata, {"general.name": "Swift", "general.alignment": 64})
        self.assertEqual((projected.tensors, projected.data_start), (full.tensors, full.data_start))
        self.assertLess(read.call_count, 100)  # batch length prefixes even for omitted vocabularies
        self.assertTrue(all(c.args[-1] != 4096 for c in read.call_args_list))
        self.assertEqual(sum(c.args[-1] == 3 for c in read.call_args_list), 1)  # tensor name only

    def test_legacy_value_override_remains_compatible(self):
        class Directory(GGUFFile):
            def _value(self, handle):
                self.offset_before_value = self._pos
                return super()._value(handle)

        kv = gstr(b"general.file_type") + struct.pack("<II", 4, 7)
        self.path.write_bytes(header(0, kv, 1))
        parsed = Directory(self.path)
        self.assertEqual(parsed.metadata, {"general.file_type": 7})
        self.assertEqual(parsed.offset_before_value, len(header(0)) + len(gstr(b"general.file_type")))

    def test_projection_still_checks_omitted_lengths_and_types(self):
        omitted = gstr(b"omit")
        for raw in (struct.pack("<IQ", 8, 999), struct.pack("<IIQ", 9, 5, 1024),
                    struct.pack("<IIQ", 9, 8, 1) + gstr(b"abc")[:-1],
                    struct.pack("<IIQ", 9, 99, 0), struct.pack("<I", 99)):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                self.path.write_bytes(header(0, omitted + raw, 1))
                GGUFFile(self.path, keep_metadata=lambda _: False)

    def test_metadata_only_file_needs_no_alignment_padding(self):
        raw = header(0, gstr(b'general.name') + struct.pack('<I', 8) + gstr(b't'), 1)
        self.path.write_bytes(raw)
        g = GGUFFile(self.path)
        self.assertEqual(g.metadata, {'general.name': 't'})
        self.assertEqual(g.tensors, [])
        self.assertGreater(g.data_start, len(raw))
        S.check_shards([self.path])
        self.assertEqual(self.path.read_bytes(), raw)

    def test_explicit_alignment_keeps_tensor_offsets(self):
        for alignment in (24, 64, 16_384, 32_776):
            with self.subTest(alignment=alignment):
                kv = gstr(b'general.alignment') + struct.pack('<II', 4, alignment)
                raw = header(1, kv, 1) + tensor(b'w', 8, 0, 0)
                start = (len(raw) + alignment - 1) // alignment * alignment
                self.path.write_bytes(raw + bytes(start - len(raw) + 32))
                g = GGUFFile(self.path)
                self.assertEqual((g.alignment, g.data_start), (alignment, start))
                S.check_shards([self.path])

    def test_large_alignment_still_requires_real_payload(self):
        key = gstr(b'general.alignment')
        raw = header(1, key + struct.pack('<II', 4, 16_384), 1) + tensor(b'w', 8, 0, 0)
        for length in (len(raw), 16_384, 16_415):
            with self.subTest(length=length):
                self.path.write_bytes(raw + bytes(length - len(raw)))
                self.assertFalse(S.whole_shard(self.path))
        wide = header(0, key + struct.pack('<IQ', 10, 2**32), 1)
        with self.assertRaisesRegex(ValueError, 'uint32'):
            GGUFFile(reader=io.BytesIO(wide), size=len(wide))

    def test_setup_reports_malformed_file_without_changing_it(self):
        for raw in (header(0, gstr(b'k') + struct.pack('<I', 99), 1),
                    header(0, struct.pack('<Q', 2**63) + bytes(4), 1)):
            with self.subTest(raw=raw.hex()):
                self.path.write_bytes(raw)
                self.assertFalse(S.whole_shard(self.path))
                out = io.StringIO()
                with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
                    S.check_shards([self.path])
                self.assertIn(self.path.name + ' is not a whole GGUF shard', out.getvalue())
                self.assertEqual(self.path.read_bytes(), raw)

    def test_unsupported_array_and_impossible_dimension_count_are_named(self):
        self.refused(header(0, gstr(b'k') + struct.pack('<IIQ', 9, 9, 0), 1))
        self.refused(header(1) + gstr(b'w') + struct.pack('<I', 2**32 - 1) + bytes(12))


if __name__ == "__main__":
    unittest.main()

class FutureHeaderContract(unittest.TestCase):
    def test_duplicate_keys_rejected_even_when_projected_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'future.gguf';entry=gstr(b'ignored')+struct.pack('<II',4,1)
            p.write_bytes(header(0,entry+entry,2))
            for keep in (None, lambda _:False):
                with self.assertRaisesRegex(ValueError,'duplicate'):
                    GGUFFile(p,keep_metadata=keep)

    def test_unknown_or_deprecated_wire_id_cannot_borrow_other_name_geometry(self):
        from gguf_reader import TensorInfo
        self.assertIsNone(TensorInfo('unknown',[32],999,'F32',0).expected_bytes())
        self.assertEqual(TensorInfo('q',[32],2,'F32',0).expected_bytes(),18)

    def test_header_max_bound_is_independent_of_sparse_weight_file_size(self):
        from gguf_reader import GGUF_LIMITS
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'huge.gguf';data=header(0,gstr(b'ignored')+struct.pack('<IQ',8,GGUF_LIMITS['MAX_HEADER_BYTES']),1)
            p.write_bytes(data)
            # Sparse file, no actual model allocation/download.
            with p.open('r+b') as f:f.truncate(GGUF_LIMITS['MAX_HEADER_BYTES']+len(data)+16)
            with self.assertRaisesRegex(ValueError,'bound'):
                GGUFFile(p,keep_metadata=lambda _:False)

    def test_rank_eight_is_recognized_but_rank_nine_and_empty_shape_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'future.gguf'
            for rank in (0,8,9):
                desc=gstr(b'w')+struct.pack('<I',rank)+struct.pack('<'+'Q'*rank,*([1]*rank))+struct.pack('<IQ',0,0)
                p.write_bytes(pad(header(1)+desc,4))
                if rank==8:self.assertEqual(GGUFFile(p).tensors[0].shape,[1]*8)
                else:
                    with self.assertRaisesRegex(ValueError,'dimension'):
                        GGUFFile(p)
