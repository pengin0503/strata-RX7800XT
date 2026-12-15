"""PLE artifact parity and byte-budget checks (no downloaded weights)."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

if __package__:
    from .gguf_reader import GGUFFile
    from .gguf_writer import GGUFWriter
else:
    from gguf_reader import GGUFFile
    from gguf_writer import GGUFWriter


TOOL = Path(__file__).with_name("ple_fp8_pack.py")
PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"


def to_bf16(a):
    return (a.astype("<f4").view("<u4") >> 16).astype("<u2")


def from_bf16(a):
    return (a.astype("<u4") << 16).view("<f4")


class PleFit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index = {}

    def shard(self, idx, payload, dtype="BF16"):
        name = f"{PREFIX}.shard_{idx}.weight"
        file = self.root / f"shard{idx}.safetensors"
        data = payload.tobytes()
        header = json.dumps({name: {"shape": list(payload.shape), "dtype": dtype,
                                    "data_offsets": [3, 3 + len(data)]}}).encode()
        file.write_bytes(struct.pack("<Q", len(header)) + header + b"pad" + data)
        self.index[name] = file.name
        (self.root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": self.index}))
        return file

    def encode(self, fmt, name, *opts):
        path = self.root / name
        args = [sys.executable, str(TOOL), "--model", str(self.root), "--out", str(path)]
        if fmt:
            args.extend(["--format", fmt])
        run = subprocess.run(args + list(opts), text=True, capture_output=True)
        return run, path

    def parse(self, path):
        h = GGUFFile(path)
        self.assertEqual(len(h.tensors), 1)
        t = h.tensors[0]
        self.assertEqual(t.name, "per_layer_token_embd.weight")
        self.assertEqual(t.type_id, 8)
        self.assertEqual(h.data_start, 4096)
        with path.open("rb") as f:
            f.seek(h.data_start + t.offset)
            raw = f.read()
        dim, rows = t.shape
        self.assertEqual(len(raw), dim // 32 * 34 * rows)
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
        scales = blocks[:, :2].copy().view("<f2").astype(np.float32)
        return (scales * blocks[:, 2:].view(np.int8)).reshape(rows, dim)

    def test_fitted_keeps_budget_and_recovers_precision_in_every_shard(self):
        rng = np.random.default_rng(42)
        a = to_bf16(rng.normal(0, 0.03, (30, 128)))
        b = to_bf16(rng.normal(0, 0.05, (19, 128)))
        a[0] = 0
        # Deliberately reverse the index order.
        self.shard(1, b)
        self.shard(0, a)
        control, control_path = self.encode("q8_0", "control.gguf")
        fitted, fitted_path = self.encode("q8_0-fit", "fitted.gguf")
        self.assertEqual(control.returncode, 0, control.stderr)
        self.assertEqual(fitted.returncode, 0, fitted.stderr)
        self.assertEqual(control_path.stat().st_size, fitted_path.stat().st_size)
        src = from_bf16(np.concatenate([a, b])).reshape(-1, 32).astype(np.float64)
        mse = lambda path: ((src - self.parse(path).reshape(-1, 32)) ** 2).sum(1)
        old, new = mse(control_path), mse(fitted_path)
        self.assertTrue(np.all(new <= old))
        self.assertLess(new.sum(), old.sum() * 0.98)
        self.assertTrue(np.all(self.parse(fitted_path)[0] == 0))

    def test_target_hash_bounds_trim_only_inaccessible_tail_padding(self):
        self.shard(0, np.full((2, 128), 0x3e00, dtype="<u2"))
        self.shard(1, np.concatenate([np.full((2, 128), 0x3d00, dtype="<u2"), np.zeros((2, 128), dtype="<u2")]))
        gguf = self.root / "target.gguf"
        writer = GGUFWriter()
        writer.add("general.architecture", "qwen4exp")
        writer.add("qwen4exp.embedding_length", 256)
        writer.add("qwen4exp.ple.heads_per_ngram", 1)
        writer.add("qwen4exp.ple.ngram_size", 3)
        writer.add("qwen4exp.ple.head_offsets", [0, 2])
        writer.add("qwen4exp.ple.head_vocab_sizes", [2, 2])
        writer.add("qwen4exp.ple.layer_multipliers", [1, 3, 5])
        writer.write(gguf)
        run, out = self.encode("q8_0-fit", "fit.gguf", "--target-gguf", str(gguf))
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(self.parse(out).shape, (4, 128))
        got = self.parse(out)
        np.testing.assert_allclose(got[:2], 0.125, atol=1e-5, rtol=0)
        np.testing.assert_allclose(got[2:], 0.03125, atol=1e-5, rtol=0)

    def test_projected_fit_guards_raw_and_both_projected_errors_across_heads(self):
        rng = np.random.default_rng(641)
        src = to_bf16(rng.normal(0, 0.1, (88, 128)))
        # The switch of projection columns is inside a shard, not on its boundary.
        self.shard(1, src[37:])
        self.shard(0, src[:37])
        pfx = PREFIX.removesuffix(".ple_embedding.ngram_embedding")
        weights = []
        for kind, count in (("key", 1024), ("value", 256)):
            tensor = f"{pfx}.{kind}_proj.weight"
            raw = to_bf16(rng.normal(0, 0.02, (count, 256)))
            weights.append(from_bf16(raw).astype(np.float64))
            h = json.dumps({tensor: {"shape": [count, 256], "dtype": "BF16",
                                     "data_offsets": [0, raw.nbytes]}}).encode()
            name = f"{kind}.safetensors"
            (self.root / name).write_bytes(struct.pack("<Q", len(h)) + h + raw.tobytes())
            self.index[tensor] = name
        for field, values in (("layer_multipliers", [1, 3, 5]), ("ngram_heads_offsets", [0, 41]),
                              ("ngram_heads_vocab_sizes", [41, 47])):
            tensor = f"{pfx}.ple_embedding.{field}"
            raw = struct.pack(f"<{len(values)}q", *values)
            header = json.dumps({tensor: {"shape": [len(values)], "dtype": "I64",
                                         "data_offsets": [0, len(raw)]}}).encode()
            (self.root / field).write_bytes(struct.pack("<Q", len(header)) + header + raw)
            self.index[tensor] = field
        (self.root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": self.index}))
        target = self.root / "target.gguf"
        writer = GGUFWriter()
        writer.add("general.architecture", "qwen4exp")
        writer.add("qwen4exp.embedding_length", 256)
        writer.add("qwen4exp.ple.heads_per_ngram", 1)
        writer.add("qwen4exp.ple.ngram_size", 3)
        writer.add("qwen4exp.ple.head_offsets", [0, 41])
        writer.add("qwen4exp.ple.head_vocab_sizes", [41, 47])
        writer.add("qwen4exp.ple.layer_multipliers", [1, 3, 5])
        writer.write(target)

        a, p = self.encode("q8_0-fit", "unweighted.gguf")
        b, q = self.encode("q8_0-project-fit", "projected.gguf", "--target-gguf", str(target))
        self.assertEqual(a.returncode, 0, a.stderr)
        self.assertEqual(b.returncode, 0, b.stderr)
        self.assertEqual(p.stat().st_size, q.stat().st_size)
        x = from_bf16(src).astype(np.float64)
        old, new = self.parse(p), self.parse(q)

        def bf16_rne(a):
            # Independent BF16 image oracle: tie-to-even on FP32 mantissas.
            bits = a.view("<u4")
            head, tail = bits >> 16, bits & 0xffff
            inc = (tail > 0x8000) | ((tail == 0x8000) & ((head & 1) != 0))
            return ((head + inc.astype(np.uint32)) << 16).view("<f4")

        for a, b in ((old - x, new - x), (bf16_rne(old) - x, bf16_rne(new) - x)):
            for i, rows in enumerate((slice(0, 41), slice(41, 88))):
                for mat in (np.eye(128), *(w[:, i * 128:(i + 1) * 128] for w in weights)):
                    prior = ((a[rows] @ mat.T) ** 2).sum(1)
                    after = ((b[rows] @ mat.T) ** 2).sum(1)
                    self.assertTrue(np.all(after <= prior + 1e-14))
                    self.assertLess(after.sum(), prior.sum())

        # A missing checkpoint projection cannot silently select an unguarded fit
        # or overwrite a previously published artifact.
        digest = q.read_bytes()
        bad, _ = self.encode("q8_0-project-fit", "value.safetensors", "--target-gguf", str(target))
        self.assertIn("cannot overwrite", bad.stderr)
        writer.add("qwen4exp.ple.layer_multipliers", [1, 3, 7])
        writer.write(target)
        bad, _ = self.encode("q8_0-project-fit", "projected.gguf", "--target-gguf", str(target))
        self.assertIn("source and target PLE hash layouts differ", bad.stderr)
        writer.add("qwen4exp.ple.layer_multipliers", [1, 3, 5])
        writer.write(target)
        (self.root / "value.safetensors").unlink()
        bad, _ = self.encode("q8_0-project-fit", "projected.gguf", "--target-gguf", str(target))
        self.assertIn("value.safetensors", bad.stderr)
        self.assertEqual(q.read_bytes(), digest)

    def test_unscaled_bf16_required(self):
        self.shard(0, np.zeros((1, 128), dtype="<u2"))
        idx = self.root / "model.safetensors.index.json"
        self.index[f"{PREFIX}.weight_scale"] = "other.safetensors"
        idx.write_text(json.dumps({"weight_map": self.index}))
        proc, out = self.encode("q8_0-fit", "fit.gguf")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("unscaled BF16", proc.stderr)
        self.assertFalse(out.exists())

    def test_default_fp8_payload_and_scale_are_unchanged(self):
        src = np.arange(160, dtype=np.uint8).reshape(1, 160)
        self.shard(0, src, dtype="F8_E4M3")
        key = f"{PREFIX}.weight_scale"
        h = json.dumps({key: {"shape": [], "dtype": "BF16", "data_offsets": [0, 2]}}).encode()
        (self.root / "scale.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + struct.pack("<H", 0x3f00))
        self.index[key] = "scale.safetensors"
        (self.root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": self.index}))
        proc, out = self.encode(None, "fp8.gguf")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        h = GGUFFile(out)
        t = h.tensors[0]
        self.assertEqual((t.name, t.shape, t.type_id), ("per_layer_token_embd.weight", [160, 1], 24))
        self.assertEqual(h.metadata["strata.ple.format"], "f8_e4m3")
        self.assertEqual(h.metadata["strata.ple.scale"], 0.5)
        with out.open("rb") as f:
            f.seek(h.data_start)
            self.assertEqual(f.read(), src.tobytes())

    def test_ambiguous_or_invalid_source_cannot_overwrite_output(self):
        self.shard(0, np.full((1, 128), 0x7F80, dtype="<u2"))  # BF16 +infinity
        final = self.root / "current.gguf"
        final.write_bytes(b"previous")
        proc, _ = self.encode("q8_0-fit", "current.gguf")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("non-finite", proc.stderr)
        self.assertEqual(final.read_bytes(), b"previous")
        self.assertFalse(list(self.root.glob("*.part")))


if __name__ == "__main__":
    unittest.main()
