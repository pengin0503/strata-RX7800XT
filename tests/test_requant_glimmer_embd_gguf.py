#!/usr/bin/env python3
"""Unit tests for tools/requant_glimmer_embd_gguf.py (Wave s11p63)."""

from __future__ import annotations

import hashlib
import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import requant_glimmer_embd_gguf as rq  # noqa: E402


def _pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _f32_list_to_bf16_bytes(vals) -> bytes:
    u32s = struct.unpack(f"<{len(vals)}I", struct.pack(f"<{len(vals)}f", *vals))
    u16s = [(u >> 16) & 0xFFFF for u in u32s]
    return struct.pack(f"<{len(vals)}H", *u16s)


def _write_synthetic_gguf(path: Path, cols: int = 512, rows: int = 32, alignment: int = 32) -> dict:
    """Create a valid GGUF v3 file containing BF16 token_embd + GSQ-RCO Q2_0(42) + IQ4_XS + F32."""
    # Deterministic smooth + spiky embedding values
    embd_vals = [
        math.sin((r * 13 + c * 7) * 0.017) * 0.35 + math.cos((r * 5 - c * 3) * 0.031) * 0.15
        for r in range(rows)
        for c in range(cols)
    ]
    embd_raw = _f32_list_to_bf16_bytes(embd_vals)

    # Untouched non-target tensors (including GSQ-RCO custom Q2_0 = 42 and IQ4_XS = 23)
    q2_0_bytes = bytes((i * 37 + 11) & 0xFF for i in range(rq.tensor_nbytes([cols, 4], rq.GGML_TYPE_Q2_0)))
    iq4_xs_bytes = bytes((i * 53 + 7) & 0xFF for i in range(rq.tensor_nbytes([cols, 4], rq.GGML_TYPE_IQ4_XS)))
    norm_bytes = struct.pack(f"<{cols}f", *[1.0 + 0.001 * i for i in range(cols)])

    tensors_spec = [
        ("token_embd.weight", [cols, rows], rq.GGML_TYPE_BF16, embd_raw),
        ("blk.0.ffn_down.weight", [cols, 4], rq.GGML_TYPE_Q2_0, q2_0_bytes),
        ("output.weight", [cols, 4], rq.GGML_TYPE_IQ4_XS, iq4_xs_bytes),
        ("output_norm.weight", [cols], rq.GGML_TYPE_F32, norm_bytes),
    ]

    # Build KV section: general.architecture + general.alignment
    kv_buf = bytearray()
    kv_buf += _pack_string("general.architecture")
    kv_buf += struct.pack("<I", rq.GGUF_VAL_STRING)
    kv_buf += _pack_string("glimmer")
    kv_buf += _pack_string("general.alignment")
    kv_buf += struct.pack("<I", rq.GGUF_VAL_UINT32)
    kv_buf += struct.pack("<I", alignment)

    # Compute tensor offsets
    offsets = []
    cur = 0
    for _, _, _, payload in tensors_spec:
        cur = rq.align_up(cur, alignment)
        offsets.append(cur)
        cur += len(payload)

    with path.open("wb") as f:
        f.write(rq.GGUF_MAGIC)
        f.write(struct.pack("<IQQ", 3, len(tensors_spec), 2))
        f.write(kv_buf)
        for (name, dims, gtype, _), off in zip(tensors_spec, offsets):
            f.write(_pack_string(name))
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<IQ", gtype, off))
        data_start = rq.align_up(f.tell(), alignment)
        f.write(b"\x00" * (data_start - f.tell()))
        for (_, _, _, payload), off in zip(tensors_spec, offsets):
            pad = (data_start + off) - f.tell()
            if pad > 0:
                f.write(b"\x00" * pad)
            f.write(payload)

    return {
        "q2_0_sha": hashlib.sha256(q2_0_bytes).hexdigest(),
        "iq4_xs_sha": hashlib.sha256(iq4_xs_bytes).hexdigest(),
        "norm_sha": hashlib.sha256(norm_bytes).hexdigest(),
    }


class TestRequantGlimmerEmbdGguf(unittest.TestCase):
    def test_roundtrip_q6k_q8_0_q4k_preserves_other_tensors_bit_for_bit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "glimmer_bf16.gguf"
            shas = _write_synthetic_gguf(in_path, cols=512, rows=32)

            expectations = [
                ("q8_0", rq.GGML_TYPE_Q8_0, 0.9999),
                ("q6_k", rq.GGML_TYPE_Q6_K, 0.9990),
                ("q4_k", rq.GGML_TYPE_Q4_K, 0.9900),
            ]
            for name, expected_type, min_cos in expectations:
                out_path = Path(tmp) / f"glimmer_{name}.gguf"
                res = rq.requantize_gguf(
                    in_path=in_path,
                    out_path=out_path,
                    target_type_name=name,
                    rmse_rows=32,
                    verify_out=True,
                )
                self.assertEqual(res["dst_type"], expected_type)
                self.assertGreater(int(res["saved_bytes"]), 0)
                self.assertTrue(res.get("verified"))
                q = res["quality"]
                assert isinstance(q, dict)
                self.assertGreater(q["cos_sim"], min_cos, f"{name} cosine sim too low: {q}")

                # Confirm alignment and exact SHA-256 of untouched Q2_0(42), IQ4_XS, F32
                out_idx = rq.parse_gguf_index(out_path)
                self.assertEqual(out_idx.n_tensors, 4)
                with out_path.open("rb") as f:
                    for t in out_idx.tensors:
                        self.assertEqual(t.offset % out_idx.alignment, 0)
                        f.seek(out_idx.data_start_offset + t.offset)
                        raw = f.read(t.n_bytes)
                        if t.name == "blk.0.ffn_down.weight":
                            self.assertEqual(t.ggml_type, rq.GGML_TYPE_Q2_0)
                            self.assertEqual(hashlib.sha256(raw).hexdigest(), shas["q2_0_sha"])
                        elif t.name == "output.weight":
                            self.assertEqual(t.ggml_type, rq.GGML_TYPE_IQ4_XS)
                            self.assertEqual(hashlib.sha256(raw).hexdigest(), shas["iq4_xs_sha"])
                        elif t.name == "output_norm.weight":
                            self.assertEqual(t.ggml_type, rq.GGML_TYPE_F32)
                            self.assertEqual(hashlib.sha256(raw).hexdigest(), shas["norm_sha"])

    def test_numpy_and_python_quantizers_match_closely(self) -> None:
        if not rq.HAS_NUMPY:
            self.skipTest("numpy not installed")
        cols = 512
        vals = [math.sin(i * 0.13) * 0.7 - math.cos(i * 0.07) * 0.3 for i in range(cols)]
        raw_f32 = struct.pack(f"<{cols}f", *vals)
        x_np = rq.decode_rows_to_f32_np(raw_f32, rq.GGML_TYPE_F32, 1, cols)

        for qtype, fn_py, fn_np in (
            (rq.GGML_TYPE_Q8_0, rq.quantize_q8_0_py, rq.quantize_q8_0_np),
            (rq.GGML_TYPE_Q6_K, rq.quantize_q6_k_py, rq.quantize_q6_k_np),
            (rq.GGML_TYPE_Q4_K, rq.quantize_q4_k_py, rq.quantize_q4_k_np),
        ):
            rec_py = rq.dequantize_bytes(fn_py(vals), qtype)
            rec_np = rq.dequantize_bytes(fn_np(x_np), qtype)
            max_diff = max(abs(a - b) for a, b in zip(rec_py, rec_np))
            self.assertLess(max_diff, 0.05, f"Python vs NumPy mismatch for qtype={qtype}: {max_diff}")

    def test_dry_run_and_safety_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "glimmer_bf16.gguf"
            _write_synthetic_gguf(in_path, cols=256, rows=8)

            # Dry run produces no output file
            res = rq.requantize_gguf(in_path, None, target_type_name="q6_k", dry_run=True, rmse_rows=8)
            self.assertGreater(int(res["saved_bytes"]), 0)

            # In-place overwrite refused
            with self.assertRaises(ValueError):
                rq.requantize_gguf(in_path, in_path, target_type_name="q6_k", force=True)

            # Non-BF16/F16/F32 tensor refused
            out_path = Path(tmp) / "bad.gguf"
            with self.assertRaises(ValueError):
                rq.requantize_gguf(
                    in_path,
                    out_path,
                    target_type_name="q6_k",
                    tensor_name="blk.0.ffn_down.weight",
                )


class RequantPublication(unittest.TestCase):
    def setUp(self):
        from unittest import mock
        self.mock = mock
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "in.gguf"
        self.out = self.root / "out.gguf"
        _write_synthetic_gguf(self.src, rows=9)

    def test_conversion_failure_preserves_existing_output_and_cleans_up(self):
        self.out.write_bytes(b"existing")
        with self.mock.patch.object(rq, "quantize_chunk", side_effect=ValueError("fixture")), self.assertRaises(ValueError):
            rq.requantize_gguf(self.src, self.out, force=True, rmse_rows=0)
        self.assertEqual(self.out.read_bytes(), b"existing")
        self.assertEqual(set(self.root.iterdir()), {self.src, self.out})

    def test_conflict_precedes_sampling(self):
        self.out.touch()
        with self.mock.patch.object(rq, "compute_quality_metrics", side_effect=AssertionError("sampled")), self.assertRaises(FileExistsError):
            rq.requantize_gguf(self.src, self.out)

    def test_hard_link_alias_preserves_input(self):
        os.link(self.src, self.out)
        before = self.src.read_bytes()
        with self.assertRaises(ValueError):
            rq.requantize_gguf(self.src, self.out, rmse_rows=0, force=True)
        self.assertEqual(self.src.read_bytes(), before)

    def test_truncated_final_tensor_checked_during_dry_run(self):
        with self.src.open("r+b") as f:
            f.truncate(self.src.stat().st_size - 1)
        with self.assertRaises(ValueError):
            rq.requantize_gguf(self.src, None, dry_run=True, rmse_rows=0)

    def test_block_alignment_required_per_row(self):
        with self.assertRaises(ValueError):
            rq.tensor_nbytes([16, 2], rq.GGML_TYPE_Q8_0)

    def test_sample_includes_tail_and_detects_collapse(self):
        self.src.write_bytes(bytes(8 * 32 * 4) + struct.pack("<32f", *([1e-10] * 32)))
        q = rq.compute_quality_metrics(self.src, 0, rq.GGML_TYPE_F32, rq.GGML_TYPE_Q8_0, 32, 9, 5)
        self.assertGreater(q["rmse"], 0)
        self.assertEqual(q["cos_sim"], 0)

    @unittest.skipUnless(rq.HAS_NUMPY, "numpy optional")
    def test_zero_scale_valid_in_strict_fp_mode(self):
        with rq.np.errstate(divide="raise", invalid="raise"):
            for dst in rq.TARGET_TYPES.values():
                raw = rq.quantize_chunk(bytes(4 * 256), rq.GGML_TYPE_F32, dst, 1, 256)
                self.assertEqual(set(rq.dequantize_bytes(raw, dst)), {0})

    def test_nonfinite_source_rejected(self):
        with self.assertRaisesRegex(ValueError, "(?i)finite"):
            rq.quantize_chunk(struct.pack("<32f", *([float("nan")] * 32)), rq.GGML_TYPE_F32, rq.GGML_TYPE_Q8_0, 1, 32)

    def test_target_type_negative_sample_count(self):
        with self.assertRaises(ValueError):
            rq.requantize_gguf(self.src, None, dry_run=True, rmse_rows=-1)

    def test_writer_does_not_requantize_sample_rows(self):
        with self.mock.patch.object(rq, "quantize_chunk", wraps=rq.quantize_chunk) as q:
            actual = rq.requantize_gguf(self.src, self.out, rmse_rows=5, verify_out=True)
        self.assertEqual(sum(c.args[3] for c in q.call_args_list), 9)
        dry = rq.requantize_gguf(self.src, None, dry_run=True, rmse_rows=5)
        self.assertEqual(actual["quality"], dry["quality"])

    def test_disk_target_and_metadata_verified_before_publication(self):
        parse = rq.parse_gguf_index
        self.out.write_bytes(b"previous")
        for payload in (True, False):
            def altered(path):
                idx = parse(path)
                if path != self.src:
                    with path.open("r+b") as f:
                        f.seek(idx.data_start_offset + idx.tensors[0].offset if payload else 0)
                        byte = f.read(1)
                        f.seek(-1, os.SEEK_CUR)
                        f.write(bytes([byte[0] ^ 1]))
                return idx
            with self.mock.patch.object(rq, "parse_gguf_index", side_effect=altered), self.assertRaises(RuntimeError):
                rq.requantize_gguf(self.src, self.out, verify_out=True, force=True, rmse_rows=0)
            self.assertEqual(self.out.read_bytes(), b"previous")

    def test_competing_writer_not_overwritten_without_force(self):
        convert = rq.quantize_chunk
        def publish_first(*args):
            self.out.write_bytes(b"arrived")
            return convert(*args)
        with self.mock.patch.object(rq, "quantize_chunk", side_effect=publish_first), self.assertRaises(FileExistsError):
            rq.requantize_gguf(self.src, self.out, rmse_rows=0)
        self.assertEqual(self.out.read_bytes(), b"arrived")

    def test_quant_geometry_and_exact_opaque_non_target_preserved(self):
        # Give one existing non-target tensor a future opaque type. Its wire
        # span including trailing alignment must survive a real verified rewrite.
        buf = bytearray(self.src.read_bytes())
        key = _pack_string("blk.0.ffn_down.weight")
        at = buf.index(key) + len(key) + 4 + 16
        struct.pack_into("<I", buf, at, 123456)
        self.src.write_bytes(buf)
        rq.requantize_gguf(self.src, self.out, verify_out=True)
        src, dst = (rq.parse_gguf_index(p) for p in (self.src, self.out))
        def raw(p, idx):
            t = idx.tensors[1]
            a = idx.data_start_offset + t.offset
            return p.read_bytes()[a:a+t.n_bytes]
        self.assertEqual(raw(self.src, src), raw(self.out, dst))

    def test_source_replaced_after_index_is_not_published(self):
        parse = rq.parse_gguf_index
        def switch(path):
            result = parse(path)
            if path == self.src:
                repl = self.root / "replacement"
                repl.write_bytes(path.read_bytes())
                os.replace(repl, path)
            return result
        with self.mock.patch.object(rq, "parse_gguf_index", side_effect=switch), self.assertRaisesRegex(ValueError, "changed"):
            rq.requantize_gguf(self.src, self.out, rmse_rows=0)
        self.assertFalse(self.out.exists())

    def test_forced_output_retains_file_permission(self):
        self.out.touch(mode=0o640)
        self.out.chmod(0o640)
        rq.requantize_gguf(self.src, self.out, rmse_rows=0, force=True)
        self.assertEqual(self.out.stat().st_mode & 0o777, 0o640)


if __name__ == "__main__":
    unittest.main()
