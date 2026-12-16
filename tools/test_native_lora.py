import unittest
import numpy as np
import native_lora as nl


class MergeTest(unittest.TestCase):
    def test_scale_and_orientation(self):
        x = np.arange(64, dtype=np.float32).reshape(2, 32)
        a = np.ones((3, 32), dtype=np.float32)
        b = np.arange(6, dtype=np.float32).reshape(2, 3)
        self.assertTrue(np.allclose(nl.merge(x, a, b, 0.5), x + (b @ a) / 2))
        self.assertTrue(np.array_equal(nl.merge(x, a, b, 0), x))

    def test_no_broadcast_or_nonfinite(self):
        x = np.zeros((2, 32), dtype=np.float32)
        a = np.ones((3, 32), dtype=np.float32)
        with self.assertRaises(ValueError):
            nl.merge(x, a, np.ones((1, 3)), 1)
        with self.assertRaises(ValueError):
            nl.merge(x, a, np.ones((2, 3)), float('nan'))

    def test_sidecar_round_trip(self):
        import tempfile
        from pathlib import Path
        gguf = nl.gguf

        def write(path, arch, data, adapter=False):
            writer = gguf.GGUFWriter(path, arch)
            if adapter:
                writer.add_string("adapter.type", "lora")
                writer.add_float32("adapter.lora.alpha", 4)
            for name, value in data.items():
                if name == "blk.3.attn_k.weight":
                    kind = gguf.GGMLQuantizationType.BF16
                    writer.add_tensor(name, gguf.quantize(value, kind), raw_dtype=kind)
                else:
                    writer.add_tensor(name, value)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()

        with tempfile.TemporaryDirectory() as tmp:
            source, adapter, output = [Path(tmp) / name for name in ("base", "adapter", "sidecar")]
            projection = "blk.3.attn_output.weight"
            other = "blk.2.attn_q.weight"
            x = np.arange(96, dtype=np.float32).reshape(3, 32) / 96
            a = np.ones((2, 32), dtype=np.float16)
            b = np.arange(6, dtype=np.float32).reshape(3, 2)
            key = "blk.3.attn_k.weight"
            base = {key: x, projection: x, other: x.astype(np.float16), "output.weight": x,
                    "token_embd.weight": x}
            weights = {name + ".lora_" + key: data for name in (projection, key, "output.weight")
                       for key, data in (("a", a), ("b", b))}
            write(source, "example", base)
            write(adapter, "example", weights, True)
            original = source.read_bytes()
            nl.build(source, adapter, output, 0.25)
            self.assertEqual(source.read_bytes(), original)
            tensors = {t.name: t for t in gguf.GGUFReader(output).tensors}
            self.assertEqual(set(tensors), {key, other, projection, "output.weight"})
            self.assertEqual(tensors[key].tensor_type, gguf.GGMLQuantizationType.BF16)
            np.testing.assert_allclose(nl.matrix(tensors[key]), x + 0.5 * (b @ a), atol=.02)
            self.assertEqual(tensors[other].data.tobytes(), base[other].tobytes())
            for name in (projection, "output.weight"):
                self.assertEqual(tensors[name].tensor_type, nl.Q8)
                np.testing.assert_allclose(nl.matrix(tensors[name]), x + 0.5 * (b @ a), atol=.025)
            with self.assertRaises(FileExistsError):
                nl.build(source, adapter, output, 1)
            write(adapter, "different", weights, True)
            with self.assertRaises(ValueError):
                nl.build(source, adapter, Path(tmp) / "invalid", 1)
            weights.pop(projection + ".lora_b")
            write(adapter, "example", weights, True)
            with self.assertRaises(ValueError):
                nl.build(source, adapter, Path(tmp) / "invalid", 1)
            self.assertFalse((Path(tmp) / "invalid").exists())


if __name__ == '__main__':
    unittest.main()
