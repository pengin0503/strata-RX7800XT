"""Host checks for bounded PEFT conversion and exact GGUF layout."""

import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from scripts import mix_lora_merge as m


_KEY = "model.layers.6.self_attn.q_proj.lora_{}.weight"


class StreamLoRA(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root / "adapter_model.safetensors"
        self.dst = self.root / "adapter.gguf"

    def write_source(self, entries):
        header, data = {}, bytearray()
        for key, dtype, shape, raw in entries:
            header[key] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data) + len(raw)])
            data += raw
        encoded = json.dumps(header).encode()
        self.src.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)

    def convert(self, **kwargs):
        return m.convert_safetensors_to_gguf(
            safetensors_path=str(self.src), output_path=str(self.dst), alpha_override=4, **kwargs
        )

    def test_exact_whole_tensor_oracle_across_chunk_boundaries(self):
        # A has a partial final Q8 block: even its full early chunks must use
        # the fallback FP16 encoding. B's 192 elements are all quantizable.
        kv = [("general.type", m.GGUF_TYPE_STRING, "adapter"),
              ("general.architecture", m.GGUF_TYPE_STRING, "qwen4moe"),
              ("general.alignment", m.GGUF_TYPE_UINT32, 32),
              ("adapter.type", m.GGUF_TYPE_STRING, "lora"),
              ("adapter.lora.alpha", m.GGUF_TYPE_FLOAT32, 4.0)]
        expected = self.root / "expected.gguf"
        for dtype in ("F16", "BF16", "F32"):
            entries = []
            for role, shape in (("A", [3, 43]), ("B", [64, 3])):
                n = math.prod(shape)
                values = [float("inf")] + [(i % 41 - 20) / 17 for i in range(1, n)]
                if dtype == "BF16":
                    raw = b"".join(struct.pack("<f", v)[2:] for v in values)
                else:
                    raw = struct.pack(f"<{n}" + ("e" if dtype == "F16" else "f"), *values)
                entries.append((_KEY.format(role), dtype, shape, raw))
            self.write_source(reversed(entries))
            for out in ("f16", "q8_0"):
                for pure in (False, True):
                    with self.subTest(dtype=dtype, out=out, pure=pure):
                        tensors = []
                        for key, _, shape, raw in entries:
                            n = math.prod(shape)
                            if out == "f16":
                                ttype = m.GGML_TYPE_F16
                                payload = m._safetensors_raw_to_f16_bytes(raw, dtype, n)
                            else:
                                vals = m._safetensors_raw_to_f32_array(raw, dtype, n)
                                ttype, payload, _ = m._encode_output_tensor(vals, out, force_pure_python=pure)
                            tensors.append((m.map_hf_peft_key_to_gguf(key)[0], shape[::-1], ttype, payload))
                        size = m.write_gguf_v3(str(expected), kv, tensors)
                        with patch.object(m, "_CONVERT_CHUNK_ELEMS", 64, create=True):
                            result = self.convert(out_dtype=out, force_pure_python=pure)
                        self.assertEqual(result["bytes_written"], size)
                        self.assertEqual(result["f16_fallback_tensors"], [tensors[0][0]] if out == "q8_0" else [])
                        self.assertEqual(self.dst.read_bytes(), expected.read_bytes())

    def test_large_tensor_has_bounded_reads_and_late_error_is_atomic(self):
        self.write_source([(_KEY.format("A"), "F32", [32, 16384], bytes(2 << 20)),
                           (_KEY.format("B"), "F32", [1, 32], bytes(128))])
        self.dst.write_bytes(b"keep")
        read = m._read_exact
        chunks = []

        def checked(fp, size):
            self.assertLessEqual(size, 1 << 20)
            if size > 1024:
                self.assertEqual(len(list(self.root.glob("*.tmp"))), 1)
                chunks.append(size)
                if len(chunks) == 2:
                    raise OSError("late read failure")
            return read(fp, size)

        with patch.object(m, "_read_exact", checked), self.assertRaisesRegex(OSError, "late read"):
            self.convert(out_dtype="q8_0")
        self.assertEqual(self.dst.read_bytes(), b"keep")
        self.assertFalse(list(self.root.glob("*.tmp")))

    def test_stream_size_must_match_header_before_publication(self):
        self.dst.write_bytes(b"keep")
        for chunk in (bytes(2), bytes(6)):
            payload = m._TensorStream(4, iter([chunk]))
            with self.assertRaisesRegex(ValueError, "byte count mismatch"):
                m.write_gguf_v3(str(self.dst), [], [("x", [2], m.GGML_TYPE_F16, payload)])
            self.assertEqual(self.dst.read_bytes(), b"keep")
            self.assertFalse(list(self.root.glob("*.tmp")))

    def test_ambiguous_or_malformed_payloads_rejected_before_read(self):
        a = (_KEY.format("A"), "F16", [4, 256], bytes(2048))
        b = (_KEY.format("B"), "F16", [256, 4], bytes(2048))
        for label, entries in (
            ("aliases", [a, b, ("base_model.model." + a[0], *a[1:])]),
            ("length", [a, (*b[:3], b[3][:-1])]),
            ("fractional shape", [a, (b[0], b[1], [256.5, 4], b[3])]),
        ):
            with self.subTest(label=label):
                self.write_source(entries)
                with patch.object(m, "_read_exact", wraps=m._read_exact) as reads, self.assertRaises(ValueError):
                    self.convert()
                self.assertEqual(len(reads.call_args_list), 2)  # header length, header only
                self.assertFalse(self.dst.exists())
