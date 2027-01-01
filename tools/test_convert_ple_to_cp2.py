"""CPU-only numerical and streaming tests for the opt-in PLE CP2 converter."""
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest('CP2 converter requires NumPy') from exc

if __package__:
    from . import convert_ple_to_cp2 as cp
else:
    import convert_ple_to_cp2 as cp


def scalar_row(row):
    """Independent translation of ple_cp2.hpp, especially ordered FP32 addition."""
    mn, mx = min(row), max(row)
    c = [mn + (mx - mn) * np.float32(i + 0.5) * np.float32(0.25) for i in range(4)]

    def buckets():
        t0, t1, t2 = [(x + y) * np.float32(0.5) for x, y in zip(c, c[1:])]
        for x in row:
            yield (3 if x >= t2 else 2) if x >= t1 else (1 if x >= t0 else 0)

    for _ in range(4):
        sums, counts = [np.float32(0)] * 4, [0] * 4
        for x, idx in zip(row, buckets()):
            sums[idx] += x
            counts[idx] += 1
        for i in range(4):
            if counts[i]:
                c[i] = sums[i] / np.float32(counts[i])
    packed = bytearray((len(row) + 3) // 4)
    for i, code in enumerate(buckets()):
        packed[i // 4] |= code << ((i % 4) * 2)
    return struct.pack("<4f", *c) + packed


class Cp2Tests(unittest.TestCase):
    def test_ordered_fp32_centroids_and_codes(self):
        rng = np.random.default_rng(222)
        for dim in (1, 7, 32, 160, 513):
            with self.subTest(dim=dim):
                rows = rng.standard_normal((17, dim), dtype=np.float32)
                rows[0] = 0
                rows[1] = np.float32(0.75)
                expected = b"".join(scalar_row(row) for row in rows)
                self.assertEqual(cp.quantize_rows_cp2(rows).tobytes(), expected)

    def test_q8_streaming_across_partial_chunks(self):
        rng = np.random.default_rng(7)
        values = rng.integers(-128, 128, size=(11, 5, 32), dtype=np.int8)
        scale = rng.uniform(0.01, 1, size=(11, 5, 1)).astype("<f2")
        blocks = np.concatenate((scale.view("u1"), values.view("u1")), axis=2)
        rows = (values * scale.astype(np.float32)).reshape(11, 160)
        name = b"per_layer_token_embd.weight"
        header = struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, len(name)) + name
        header += struct.pack("<IQQIQ", 2, 160, 11, cp.GGML_TYPE_Q8_0, 0)
        with tempfile.TemporaryDirectory() as td:
            src, dst = Path(td) / "ple.gguf", Path(td) / "ple.ple2"
            src.write_bytes(header + b"\0" * (-len(header) % 32) + blocks.tobytes())
            cp.convert_gguf_to_ple2(src, dst, chunk_rows=4, quiet=True)
            self.assertEqual(dst.read_bytes()[24:], b"".join(scalar_row(row) for row in rows))

    @staticmethod
    def swift_pair(td):
        rng = np.random.default_rng(71)
        blocks = rng.integers(0, 256, size=(41, 4, 34), dtype=np.uint8)
        blocks[:, :, :2] = np.array([0, 56], dtype=np.uint8)  # fp16 0.5
        name = b"per_layer_token_embd.weight"
        header = struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, len(name)) + name
        header += struct.pack("<IQQIQ", 2, 128, len(blocks), cp.GGML_TYPE_Q8_0, 0)
        src, dst = Path(td) / "ple.gguf", Path(td) / "ple.ple2"
        src.write_bytes(header + b"\0" * (-len(header) % 32) + blocks.tobytes())
        cp.convert_gguf_to_ple2(src, dst, chunk_rows=9, quiet=True)
        return src, dst

    def test_repeated_conversion_keeps_payload_and_binding_inode(self):
        with tempfile.TemporaryDirectory() as td:
            src, dst = self.swift_pair(td)
            binding = Path(str(dst) + ".src")
            before = [(p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in (dst, binding)]
            cp.convert_gguf_to_ple2(src, dst, chunk_rows=7, quiet=True)
            cp.verify_binding(src, dst)
            self.assertEqual(before, [(p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in (dst, binding)])
            # A corrupted output is repaired, not trusted on size alone.
            data = dst.read_bytes()
            dst.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
            cp.convert_gguf_to_ple2(src, dst, chunk_rows=5, quiet=True)
            self.assertEqual(dst.read_bytes(), data)
            cp.verify_binding(src, dst)

    def test_swift_binding_verify_both_hashes_before_refreshing_file_identity(self):
        with tempfile.TemporaryDirectory() as td:
            src, dst = self.swift_pair(td)
            binding = Path(str(dst) + ".src")
            self.assertTrue(binding.is_file())
            for file in (src, dst):
                before = binding.read_bytes()
                data = file.read_bytes()
                file.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    cp.verify_binding(src, dst)
                self.assertEqual(binding.read_bytes(), before)
                file.write_bytes(data)
                cp.verify_binding(src, dst)
                self.assertEqual(dst.stat().st_size, 24 + 41 * 48)

    @unittest.skipUnless(sys.platform == "linux" and shutil.which("g++"), "Linux host compiler required")
    def test_swift_pletable_packed_cp2_and_stale_pair_rejection(self):
        engine = Path(__file__).resolve().parents[1] / "engine"
        with tempfile.TemporaryDirectory() as td:
            src, dst = self.swift_pair(td)
            exe = Path(td) / "ple_cp2_table"
            include = Path(td) / "strata/core"
            include.mkdir(parents=True)
            (include / "geometry_selected.hpp").write_text('#include "strata/core/geometries/q4_lite.hpp"\n')
            subprocess.run(["g++", "-std=c++20", "-pthread", "-I" + td, "-Iinclude",
                            "tests/ngram/ple_cp2_table_test.cpp", "src/kernels/ngram.cpp",
                            "src/ngram/ple_reader.cpp", "src/artifact/dequant.cpp",
                            "src/platform/direct_file.cpp", "src/platform/memory.cpp", "-o", exe],
                           cwd=engine, check=True, timeout=120)

            def run(mode):
                subprocess.run([exe, src, dst, mode], check=True, timeout=10)

            # Exercise native Swift metadata in the same production-linked
            # fixture; no model weights, CP2 conversion or payload required.
            meta = Path(td) / "meta.gguf"
            def field(name, data, fmt="Q", typ=10):
                key = ("qwen4exp.ple." + name).encode()
                encoded = struct.pack("<Q", len(key)) + key
                if data is None:
                    return encoded + struct.pack("<II", 4, 1)
                return encoded + struct.pack("<IIQ", 9, typ, len(data)) + struct.pack("<" + fmt * len(data), *data)

            def check_meta(mode, *fields):
                data = struct.pack("<4sIQQ", b"GGUF", 3, 0, len(fields)) + b"".join(fields)
                meta.write_bytes(data + bytes(-len(data) % 32))
                subprocess.run([exe, meta, dst, mode], check=True, timeout=10)

            mult = field("layer_multipliers", [2**64 - 1, 123, 456])
            vocab = field("head_vocab_sizes", [2] * 16, "I", 4)
            offsets = field("head_offsets", [0] * 15 + [2**32 - 2])
            check_meta("meta_absent")
            check_meta("meta_ok", mult, vocab, offsets)
            check_meta("meta_bad", mult, offsets)
            check_meta("meta_bad", field("layer_multipliers", None))
            check_meta("meta_bad", field("layer_multipliers", [1, 2, 3], "f", 6), vocab, offsets)
            check_meta("meta_bad", field("layer_multipliers", [1, 2]), vocab, offsets)
            for value in (0, 3, 2**64 - 1):
                check_meta("meta_bad", mult, field("head_vocab_sizes", [2] * 15 + [value]), offsets)
            for value in (2**32, 2**64 - 1):
                check_meta("meta_bad", mult, vocab, field("head_offsets", [0] * 15 + [value]))

            run("ok")
            run("mmap")
            run("budget")
            run("headroom")
            for target in (src, dst):
                original = target.read_bytes()
                target.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
                run("binding")
                target.write_bytes(original)
                cp.verify_binding(src, dst)
            run("ok")
            Path(str(dst) + ".src").unlink()
            run("binding")
            cp.write_ple2_file(dst, np.zeros((40, 128), np.float32))
            run("geometry")
            cp.write_ple2_file(dst, np.zeros((41, 160), np.float32))
            run("geometry")

    def test_never_overwrite_source_or_publish_empty_table(self):
        with tempfile.TemporaryDirectory() as td:
            src, dst = Path(td) / "ple.gguf", Path(td) / "ple.ple2"
            for dims in ((0, 32), (2, 0), (2, 32)):
                cp._write_minimal_gguf_f32(src, "per_layer_token_embd.weight", np.zeros(dims, np.float32))
                with self.subTest(dims=dims), self.assertRaises(ValueError):
                    cp.convert_gguf_to_ple2(src, dst if 0 in dims else src, quiet=True)
                self.assertEqual(src.read_bytes()[:4], b"GGUF")
                self.assertFalse(dst.exists())

    def test_cannot_silently_use_trunk_embedding_for_ple(self):
        name = "token_embd.weight"
        tensors = [cp.GgufTensorInfo(n, (128, 10), cp.GGML_TYPE_F32, 0) for n in (name, "output.weight", "blk.1.ple_key.weight")]
        header = cp.GgufHeader(3, 32, 0, {}, tensors)
        with self.assertRaises(KeyError):
            cp.select_ple_tensor(header, None)
        self.assertEqual(cp.select_ple_tensor(header, name).name, name)


if __name__ == "__main__":
    unittest.main()
