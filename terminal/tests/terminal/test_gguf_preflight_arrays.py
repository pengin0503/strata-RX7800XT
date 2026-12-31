"""A tokenizer's string arrays can dominate GGUF preview even though no string is needed."""
import io
import os
import tempfile
from pathlib import Path
import random
import struct
import unittest
from unittest import mock

from strata_control import gguf_preflight as gp
from strata_control.profiles import ProfileError


class Counted(io.BytesIO):
    reads = seeks = 0

    def read(self, *args):
        self.reads += 1
        return super().read(*args)

    def seek(self, *args):
        self.seeks += 1
        return super().seek(*args)


def packed(values):
    return struct.pack("<IQ", 8, len(values)) + b"".join(struct.pack("<Q", len(v)) + v for v in values)


class TokenizerArray(unittest.TestCase):
    def check(self, data, count):
        stream = Counted(data + b"next")
        reader = gp._Reader(stream, len(data) + 4)
        self.assertEqual(reader.value(9), (8, count))
        self.assertEqual(reader.used, len(data))
        self.assertEqual(stream.tell(), len(data))
        self.assertEqual(stream.read(4), b"next")
        return stream

    def test_large_array_has_bounded_buffered_io(self):
        count = 131072
        data = struct.pack("<IQ", 8, count) + (struct.pack("<Q", 6) + b"abcdef") * count
        stream = self.check(data, count)
        self.assertLess(stream.reads, 128)
        self.assertLess(stream.seeks, 128)

    def test_length_split_at_all_alignment_offsets_and_large_skips(self):
        for n in range(8):
            with self.subTest(alignment=n):
                values = [b"a" * n] + [b""] * 8191 + [b"x" * 100000, b"b", b""]
                self.check(packed(values), len(values))

    def test_some_strings_are_empty_or_non_utf8_or_all_are_empty(self):
        randoms = random.Random(419)
        self.check(packed([]), 0)
        for n in (1, 2, 3, 4, 33, 129, 8191, 8192, 8193, 39817):
            lengths = [randoms.randrange(80) for _ in range(n)]
            self.check(packed([b"\xff" * k for k in lengths]), n)
            self.check(packed([b""] * n), n)

    def test_rejections_still_apply_inside_and_across_windows(self):
        valid = packed([b"ab"] * 10000)
        bad = [
            valid[:-1],
            valid[:-10],
            struct.pack("<IQ", 8, gp.MAX_ARRAY_ITEMS + 1),
            struct.pack("<IQQ", 8, 1, gp.MAX_STRING_BYTES + 1),
            struct.pack("<IQ", 8, 8193) + struct.pack("<Q", 0) * 8192 + struct.pack("<Q", gp.MAX_STRING_BYTES + 1),
        ]
        for data in bad:
            with self.assertRaises(ProfileError):
                gp._Reader(io.BytesIO(data), len(data)).value(9)
        with mock.patch.object(gp, "MAX_HEADER_BYTES", len(valid) - 1), self.assertRaises(ProfileError):
            gp._Reader(io.BytesIO(valid), len(valid)).value(9)


class ValidatedDirectoryReuse(unittest.TestCase):
    def test_followup_consumers_skip_reopening_metadata_and_directory(self):
        from tests.terminal.test_models_unrestricted_rx7800xt import build_gguf
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"STRATA_NATIVE_HELPERS":"off"}):
            p = Path(d)/"model.gguf"
            p.write_bytes(build_gguf(architecture="llama", general_name="Reusable",
                                     tokenizer_model="llama",include_merges=False,
                                     tensors=[("blk.0.attn_q.weight",(32,),0,128)]))
            gp.inspect_metadata(p)
            with mock.patch.object(gp._Reader,"take",side_effect=AssertionError("unneeded header read")):
                shapes={}
                self.assertEqual(gp.tensor_types(p,shapes=shapes),{"blk.0.attn_q.weight":0})
                self.assertEqual(shapes,{"blk.0.attn_q.weight":(32,)})
                self.assertEqual(gp.general_name(p),"Reusable")
            # Same size changed name and tensor identity must not return the old result.
            before=p.stat()
            p.write_bytes(build_gguf(architecture="llama",general_name="Changed!",
                                     tokenizer_model="llama",include_merges=False,
                                     tensors=[("blk.0.attn_k.weight",(32,),0,128)]))
            os.utime(p,ns=(before.st_atime_ns,before.st_mtime_ns))
            self.assertEqual(gp.tensor_types(p),{"blk.0.attn_k.weight":0})
            self.assertEqual(gp.general_name(p),"Changed!")

    def test_repeated_summary_reuses_verified_header_but_not_caller_mutations(self):
        from tests.terminal.test_models_unrestricted_rx7800xt import build_gguf
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"STRATA_NATIVE_HELPERS":"off"}):
            p=Path(d)/"model.gguf"
            p.write_bytes(build_gguf(architecture="llama"))
            original=gp.inspect_metadata(p)
            original["tensor_types"]["forged"]=99
            original["architecture"]="forged"
            with mock.patch.object(gp._Reader,"take",side_effect=AssertionError("unneeded repeated header read")):
                fresh=gp.inspect_metadata(p)
                self.assertEqual(fresh["architecture"],"llama")
                self.assertNotIn("forged",fresh["tensor_types"])
            p.write_bytes(build_gguf(architecture="qwen"))
            self.assertEqual(gp.inspect_metadata(p)["architecture"],"qwen")

    @unittest.skipUnless(hasattr(os,"mkfifo"),"POSIX FIFO")
    def test_advisory_hints_reject_nonregular_source(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"model.gguf"
            os.mkfifo(p)
            self.assertIsNone(gp.model_metadata_hints(p))
            self.assertIsNone(gp.general_name(p))


class OrderedHints(unittest.TestCase):
    def test_late_architecture_and_geometry_select_correct_namespace_and_reuse_cache(self):
        def text(raw):
            b=raw.encode("utf8")
            return struct.pack("<Q",len(b))+b
        def kv(key,kind,value):
            return text(key)+struct.pack("<I",kind)+value
        entries=[kv("dummy"+str(i),4,struct.pack("<I",i)) for i in range(70)]
        entries += [
            kv("tokenizer.ggml.tokens",9,packed([b"a",b"b"])),
            kv("vision.block_count",4,struct.pack("<I",99)),
            kv("future_nano.block_count",10,struct.pack("<Q",40)),
            kv("general.architecture",8,text("future_nano")),
            kv("future_nano.embedding_length",4,struct.pack("<I",4096)),
            kv("vision.embedding_length",4,struct.pack("<I",768)),
        ]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"model.gguf"
            p.write_bytes(struct.pack("<4sIQQ",b"GGUF",3,0,len(entries))+b"".join(entries))
            self.assertEqual(gp.model_metadata_hints(p,architecture_only=True)["arch"],"future_nano")
            expected={"arch":"future_nano","layers":40,"hidden":4096,"vocab":2}
            result=gp.model_metadata_hints(p)
            self.assertEqual(result,expected)
            result["layers"]=1
            with mock.patch.object(gp._Reader,"take",side_effect=AssertionError("redundant header read")):
                self.assertEqual(gp.model_metadata_hints(p),expected)
            p.write_bytes(p.read_bytes().replace(b"future_nano",b"future_xxxx"))
            self.assertEqual(gp.model_metadata_hints(p)["arch"],"future_xxxx")
