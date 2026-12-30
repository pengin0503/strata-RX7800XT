"""Small real GGUFs exercise the calibration and byte-budget decisions."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

if __package__:
    from . import quant_tail as qt
    from .verify_kld_gate import tail_mean
else:
    import quant_tail as qt
    from verify_kld_gate import tail_mean


class QuantTail(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.x = np.random.default_rng(42).normal(size=(101, 32)).astype(np.float32)
        self.weights = self.x[:9].copy()
        self.paths = []
        gguf = qt.gguf
        for kind in ("F32", "Q4_0", "Q8_0"):
            path = self.root / f"{kind}.gguf"
            writer = gguf.GGUFWriter(path, "example")
            dtype = gguf.GGMLQuantizationType[kind]
            for name in ("output.weight", "token_embd.weight"):
                writer.add_tensor(name, gguf.quantize(self.weights, dtype), raw_dtype=dtype)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            self.paths.append(path)

    def test_exact_projection_and_selection(self):
        def run(**limits):
            return qt.evaluate(self.paths[0], self.paths[1:], "output.weight",
                               activations=self.x, **limits)
        report = run()
        self.assertEqual(report["selected"], str(self.paths[2]))
        q4 = report["candidates"][0]
        gguf = qt.gguf
        dtype = gguf.GGMLQuantizationType.Q4_0
        w = gguf.dequantize(gguf.quantize(self.weights, dtype), dtype)
        ref = self.x.astype(float) @ self.weights.T
        errs = np.linalg.norm(self.x.astype(float) @ w.T - ref, axis=1)
        scale = np.sqrt(np.mean(np.sum(ref**2, axis=1)))
        self.assertAlmostEqual(q4["peak"], max(errs) / scale)
        self.assertEqual(run(max_bytes=162)["selected"], str(self.paths[1]))
        self.assertEqual(run(max_tail=1.)["selected"], str(self.paths[1]))
        self.assertIsNone(run(max_tail=0.)["selected"])
        run_bad = self.x.copy()
        run_bad[5, 3] = np.nan
        with self.assertRaises(ValueError):
            qt.evaluate(self.paths[0], self.paths[1:], "output.weight", activations=run_bad)

    def test_embedding_lookup_and_bounds(self):
        def lookup(ids):
            return qt.evaluate(self.paths[0], self.paths[1:], "token_embd.weight", ids=np.array(ids))
        self.assertEqual(lookup([1, 2, 2, 8])["samples"], 4)
        for ids in ([-1], [9], []):
            with self.assertRaises(ValueError):
                lookup(ids)

    def test_same_model_inode_rejected(self):
        import os
        path = self.root / "alias.gguf"
        os.link(self.paths[0], path)
        with self.assertRaisesRegex(ValueError, "distinct"):
            qt.evaluate(self.paths[0], [path], "output.weight", activations=self.x)

    def test_repeated_ids_are_dequantized_once_but_remain_weighted(self):
        from unittest.mock import patch
        ids = np.array([8, 8, 1, 8, 1] * 60)
        with patch.object(qt, "_rows", wraps=qt._rows) as read:
            report = qt.evaluate(self.paths[0], self.paths[1:], "token_embd.weight", ids=ids)
        self.assertEqual(sum(len(x.args[2]) for x in read.call_args_list), 2 * 3)
        self.assertEqual(report["samples"], len(ids))
        dtype = qt.gguf.GGMLQuantizationType.Q4_0
        alt = qt.gguf.dequantize(qt.gguf.quantize(self.weights, dtype), dtype).astype(float)[ids]
        ref = self.weights.astype(float)[ids]
        e = qt._energy(alt - ref)
        self.assertEqual(report["candidates"][0]["worst_sample"], int(e.argmax()))
        self.assertAlmostEqual(report["candidates"][0]["rms"], np.sqrt(e.mean() / qt._energy(ref).mean()))

    def test_joint_tail_matches_fractional_reference(self):
        # Includes tiny panels, repeated maxima and fractional 1%/10% tails.
        values = np.random.default_rng(22).integers(0, 17, 1001).astype(float)
        for n in (1, 2, 9, 10, 11, 99, 100, 101, 999, 1001):
            with self.subTest(n=n):
                self.assertEqual(qt._tails(values[:n].copy()), tuple(tail_mean(values[:n], p) for p in (1, 10)))

    def test_bad_calibration_fails_before_candidate_io(self):
        from unittest.mock import patch
        bad = self.x.copy()
        bad[-1, -1] = np.nan
        with patch.object(qt, "_read", wraps=qt._read) as read, self.assertRaisesRegex(ValueError, "Nonfinite calibration"):
            qt.evaluate(self.paths[0], self.paths[1:], "output.weight", activations=bad)
        self.assertEqual(read.call_count, 1)
