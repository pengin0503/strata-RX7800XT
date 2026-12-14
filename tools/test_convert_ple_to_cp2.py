"""CPU-only numerical and streaming tests for the opt-in PLE CP2 converter."""
import struct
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
