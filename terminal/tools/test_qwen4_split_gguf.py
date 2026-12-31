"""tools/test_qwen4_split_gguf.py - the 40-block trunk view of a qwen4exp file (tools/qwen4_split_gguf.py).

    python tools/test_qwen4_split_gguf.py [-v]

A tiny synthetic file carries the three merged tensors, an ordinary one, an in-file MTP block (blk.2 with
block_count 3 / nextn_predict_layers 1) and a PLE table.  The test checks the output's metadata (trunk
block_count, no nextn, the per-layer arrays cut to the trunk, no split.*) and that each merged tensor became the
canonical pair with the source rows, byte for byte - the parts are slices, never a re-quantization.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()
import qwen4_split_gguf as SPLIT  # noqa: E402

# The synthetic geometry: state 2 x group 2 -> 4 qk values, value 8 -> qkv 16, gate 8; hc 2, low rank 4.
N, STATE, GROUP, INNER, HC, LR = 16, 2, 2, 8, 2, 4
QKV, GATE, BETA = 2 * STATE * GROUP + INNER, INNER, INNER // STATE
META = {
    "qwen4exp.block_count": 3,              # 2 trunk + the MTP block
    "qwen4exp.nextn_predict_layers": 1,
    "qwen4exp.embedding_length": N,
    "qwen4exp.ssm.state_size": STATE,
    "qwen4exp.ssm.group_count": GROUP,
    "qwen4exp.ssm.inner_size": INNER,
    "qwen4exp.hyper_connection.count": HC,
    "qwen4exp.hyper_connection.low_rank": LR,
}


def write_fixture(path: Path, *, second_head=False, omit_block=False) -> dict[str, np.ndarray]:
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    for key, val in META.items():
        w.add_key_value(key, val, gguf.GGUFValueType.UINT32)
    # one entry per BLOCK (trunk + tail), as the published file lists them
    w.add_key_value("qwen4exp.attention.compress_ratios", [0, 4, 4], gguf.GGUFValueType.ARRAY,
                    gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.attention.recurrent_layers", [1, 0, 1], gguf.GGUFValueType.ARRAY,
                    gguf.GGUFValueType.UINT32)
    # numpy rows are the GGUF ne1 (output) rows; dim 0 (ne0) is the contiguous row width
    vals = {
        "blk.0.attn_qkv_gate.weight": np.arange(N * (QKV + GATE), dtype=np.float32).reshape(QKV + GATE, N),
        "blk.0.ssm_beta_alpha.weight": np.arange(N * 2 * BETA, dtype=np.float32).reshape(2 * BETA, N),
        "blk.0.hc_attn_down_inject.weight": np.arange(N * (LR + HC), dtype=np.float32).reshape(LR + HC, N),
        "blk.0.plain.weight": np.arange(N * 3, dtype=np.float32).reshape(3, N),
        "blk.2.mtp.weight": np.arange(N * 2, dtype=np.float32).reshape(2, N),
        "per_layer_token_embd.weight": np.arange(4 * 2, dtype=np.float32).reshape(2, 4),
    }
    if second_head:
        vals["blk.1.mtp.weight"] = np.zeros((2, N), dtype=np.float32)
    elif not omit_block:
        vals["blk.1.plain.weight"] = np.zeros((2, N), dtype=np.float32)
    for name, arr in vals.items():
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return vals


class TrunkView(unittest.TestCase):
    def run_split(self, src, out, *args):
        argv = ["split", "--gguf", str(src), "--out", str(out), *map(str, args)]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            return SPLIT.main()

    def write_shards(self, folder, *, fault=None, separate_ple=False):
        rows = np.arange(N * (QKV + GATE), dtype=np.float32).reshape(-1, N)
        parts = [
            {"blk.0.plain.weight": rows[:1]},
            {"blk.1.attn_qkv_gate.weight": rows, "output.weight": rows[:2]},
            {"blk.2.mtp.weight": rows[-3:], "per_layer_token_embd.weight": rows[-1:]},
        ]
        if separate_ple:
            parts = [{**parts[0], **parts[1], "blk.2.mtp.weight": rows[-3:],
                      "token_embd.weight": rows[:2], "output_norm.weight": rows[0]},
                     {"per_layer_token_embd.weight": rows[-1:]}]
        paths = []
        for i, tensors in enumerate(parts):
            path = folder / f"swift-{i+1:05d}-of-{len(parts):05d}.gguf"
            paths.append(path)
            if i and fault == "missing":
                continue
            w = gguf.GGUFWriter(str(path), arch="qwen4exp")
            meta = {**(META if not i else {}), "split.no": i, "split.count": len(parts),
                    "split.tensors.count": sum(map(len, parts))}
            if i == 1 and fault == "duplicate":
                tensors["blk.0.plain.weight"] = tensors.pop("output.weight")
            if i == 1 and fault == "ordinal":
                meta["split.no"] = 0
            if fault == "total":
                meta["split.tensors.count"] += 1
            for key, val in meta.items():
                w.add_key_value(key, val, gguf.GGUFValueType.UINT32)
            for name, data in tensors.items():
                w.add_tensor(name, data)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
        return paths, rows

    def test_stream_three_shards_with_merged_rows_and_separate_mtp(self):
        with tempfile.TemporaryDirectory() as td:
            paths, rows = self.write_shards(Path(td))
            out, mtp = Path(td) / "trunk", Path(td) / "mtp"
            with patch.object(SPLIT, "STREAM_CHUNK_BYTES", 13):
                self.assertEqual(self.run_split(paths[0], out, "--mtp-out", mtp), 0)
            trunk = gguf.GGUFReader(out)
            tensors = {t.name: t.data for t in trunk.tensors}
            self.assertNotIn("split.count", trunk.fields)
            self.assertNotIn("per_layer_token_embd.weight", tensors)
            np.testing.assert_array_equal(tensors["blk.1.attn_gate.weight"], rows[QKV:])
            np.testing.assert_array_equal(tensors["output.weight"], rows[:2])
            np.testing.assert_array_equal(gguf.GGUFReader(mtp).tensors[0].data, rows[-3:])

    def test_separate_catalog_ple_does_not_need_standard_sibling_name(self):
        with tempfile.TemporaryDirectory() as td:
            paths, _ = self.write_shards(Path(td), separate_ple=True)
            shared = paths[1].rename(Path(td) / "shared-ple.gguf")
            original = shared.read_bytes()
            out = Path(td) / "trunk"
            out.write_bytes(b"old")
            self.assertEqual(self.run_split(paths[0], out), 1)
            self.assertEqual(out.read_bytes(), b"old")
            self.assertEqual(self.run_split(paths[0], shared, "--ple-gguf", shared), 1)
            self.assertEqual(shared.read_bytes(), original)
            self.assertEqual(self.run_split(paths[0], out, "--ple-gguf", shared), 0)
            self.assertEqual(shared.read_bytes(), original)

    def test_unconfirmed_ple_cannot_mask_a_missing_tensor(self):
        with tempfile.TemporaryDirectory() as td:
            paths, _ = self.write_shards(Path(td), separate_ple=True, fault="missing")
            out = Path(td) / "trunk"
            self.assertEqual(self.run_split(paths[0], out), 1)
            self.assertFalse(out.exists())
            wrong = Path(td) / "other.gguf"
            write_fixture(wrong)
            self.assertEqual(self.run_split(paths[0], out, "--ple-gguf", wrong), 1)
            self.assertFalse(out.exists())

    def test_invalid_shards_leave_existing_output_intact(self):
        for fault in ("missing", "ordinal", "duplicate", "total", "start-at-two"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as td:
                paths, _ = self.write_shards(Path(td), fault=fault)
                out = Path(td) / "trunk"
                out.write_bytes(b"old")
                self.assertEqual(self.run_split(paths[1 if fault == "start-at-two" else 0], out), 1)
                self.assertEqual(out.read_bytes(), b"old")

    def test_rejects_inconsistent_row_plan_before_writing(self):
        with tempfile.TemporaryDirectory() as td:
            src, out = Path(td) / "src", Path(td) / "trunk"
            with patch.dict(META, {"qwen4exp.ssm.inner_size": INNER + STATE}):
                write_fixture(src)
            out.write_bytes(b"original")
            self.assertEqual(self.run_split(src, out), 1)
            self.assertEqual(out.read_bytes(), b"original")

    def test_rejects_outputs_aliasing_each_other_or_source(self):
        with tempfile.TemporaryDirectory() as td:
            src, alias, out = (Path(td) / n for n in ("src", "alias", "out"))
            write_fixture(src)
            alias.hardlink_to(src)
            with patch.object(SPLIT, "_stream_write_gguf") as write:
                for trunk, mtp in ((out, out), (alias, out), (out, src)):
                    with self.subTest(trunk=trunk, mtp=mtp):
                        self.assertEqual(self.run_split(src, trunk, "--mtp-out", mtp), 1)
                write.assert_not_called()

    def test_split_cannot_overwrite_another_source_shard(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "model-00001-of-00002.gguf"
            sibling = Path(td) / "model-00002-of-00002.gguf"
            write_fixture(src)
            sibling.write_bytes(b"PLE data")
            self.assertEqual(self.run_split(src, sibling), 1)
            self.assertEqual(sibling.read_bytes(), b"PLE data")

    def test_partial_trunk_cannot_be_published_as_standalone(self):
        with tempfile.TemporaryDirectory() as td:
            src, out = Path(td) / "src", Path(td) / "trunk"
            write_fixture(src, omit_block=True)
            self.assertEqual(self.run_split(src, out), 1)
            self.assertFalse(out.exists())

    def test_missing_mtp_never_produces_placeholder(self):
        with tempfile.TemporaryDirectory() as td:
            src, out, mtp = (Path(td) / n for n in ("src", "trunk", "mtp"))
            with patch.dict(META, {"qwen4exp.nextn_predict_layers": 0}):
                write_fixture(src)
            self.assertEqual(self.run_split(src, out, "--mtp-out", mtp), 1)
            self.assertFalse(mtp.exists())
            self.assertFalse(out.exists())

    def test_all_tail_blocks_are_excluded_from_trunk(self):
        with tempfile.TemporaryDirectory() as td:
            src, out, mtp = (Path(td) / n for n in ("src", "trunk", "mtp"))
            with patch.dict(META, {"qwen4exp.nextn_predict_layers": 2}):
                write_fixture(src, second_head=True)
            self.assertEqual(self.run_split(src, out, "--mtp-out", mtp), 0)
            self.assertFalse(any(t.name.startswith(("blk.1.", "blk.2.")) for t in gguf.GGUFReader(out).tensors))
            self.assertEqual({t.name for t in gguf.GGUFReader(mtp).tensors},
                             {"blk.1.mtp.weight", "blk.2.mtp.weight"})

    def test_failure_while_writing_mtp_keeps_both_previous_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            src, out, mtp = (Path(td) / n for n in ("src", "trunk", "mtp"))
            write_fixture(src)
            out.write_bytes(b"old trunk")
            mtp.write_bytes(b"old mtp")
            original_write = SPLIT._stream_write_gguf

            def fail_last(w, src, plan):
                if len(plan) == 1:
                    raise OSError("disk full")
                return original_write(w, src, plan)
            with patch.object(SPLIT, "_stream_write_gguf", fail_last):
                with self.assertRaisesRegex(OSError, "disk full"):
                    self.run_split(src, out, "--mtp-out", mtp)
            self.assertEqual(out.read_bytes(), b"old trunk")
            self.assertEqual(mtp.read_bytes(), b"old mtp")

    def test_trunk_metadata_and_splits(self):
        with tempfile.TemporaryDirectory() as td:
            src, out = Path(td) / "model.gguf", Path(td) / "trunk.gguf"
            vals = write_fixture(src)
            argv = sys.argv
            sys.argv = ["qwen4_split_gguf.py", "--gguf", str(src), "--out", str(out)]
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(SPLIT.main(), 0)
            finally:
                sys.argv = argv

            r = gguf.GGUFReader(str(out))
            meta = {k: f.contents() for k, f in r.fields.items()}
            self.assertEqual(meta["qwen4exp.block_count"], 2)          # 3 - nextn 1
            self.assertNotIn("qwen4exp.nextn_predict_layers", meta)
            self.assertEqual(list(meta["qwen4exp.attention.compress_ratios"]), [0, 4])
            self.assertEqual(list(meta["qwen4exp.attention.recurrent_layers"]), [1, 0])
            for key in ("split.count", "split.no", "split.tensors.count"):
                self.assertNotIn(key, meta)

            t = {x.name: x for x in r.tensors}
            self.assertNotIn("blk.0.attn_qkv_gate.weight", t)
            self.assertNotIn("blk.2.mtp.weight", t)
            self.assertNotIn("per_layer_token_embd.weight", t)
            self.assertEqual(list(t["blk.0.attn_qkv.weight"].shape), [N, QKV])
            self.assertEqual(list(t["blk.0.attn_gate.weight"].shape), [N, GATE])
            self.assertEqual(list(t["blk.0.ssm_beta.weight"].shape), [N, BETA])
            self.assertEqual(list(t["blk.0.ssm_alpha.weight"].shape), [N, BETA])
            self.assertEqual(list(t["blk.0.hc_attn_down.weight"].shape), [N, LR])
            self.assertEqual(list(t["blk.0.hc_attn_inject.weight"].shape), [N, HC])
            self.assertEqual(list(t["blk.0.plain.weight"].shape), [N, 3])

            # the rows are the source rows, in order (qkv rows then gate rows, beta then alpha, down then inject)
            qkv = vals["blk.0.attn_qkv_gate.weight"]
            np.testing.assert_array_equal(np.asarray(t["blk.0.attn_qkv.weight"].data), qkv[:QKV])
            np.testing.assert_array_equal(np.asarray(t["blk.0.attn_gate.weight"].data), qkv[QKV:])
            ba = vals["blk.0.ssm_beta_alpha.weight"]
            np.testing.assert_array_equal(np.asarray(t["blk.0.ssm_beta.weight"].data), ba[:BETA])
            np.testing.assert_array_equal(np.asarray(t["blk.0.ssm_alpha.weight"].data), ba[BETA:])
            hc = vals["blk.0.hc_attn_down_inject.weight"]
            np.testing.assert_array_equal(np.asarray(t["blk.0.hc_attn_down.weight"].data), hc[:LR])
            np.testing.assert_array_equal(np.asarray(t["blk.0.hc_attn_inject.weight"].data), hc[LR:])

    def test_streaming_sha256_and_mtp_out(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "model.gguf"
            out_a = Path(td) / "trunk_a.gguf"
            out_b = Path(td) / "trunk_b.gguf"
            mtp_out = Path(td) / "mtp.gguf"
            vals = write_fixture(src)

            # Run without --mtp-out
            argv = sys.argv
            try:
                sys.argv = ["qwen4_split_gguf.py", "--gguf", str(src), "--out", str(out_a)]
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(SPLIT.main(), 0)
                # Run with --mtp-out and small streaming chunk size to exercise multi-chunk streaming
                old_chunk = SPLIT.STREAM_CHUNK_BYTES
                SPLIT.STREAM_CHUNK_BYTES = 17
                try:
                    sys.argv = ["qwen4_split_gguf.py", "--gguf", str(src), "--out", str(out_b), "--mtp-out", str(mtp_out)]
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(SPLIT.main(), 0)
                finally:
                    SPLIT.STREAM_CHUNK_BYTES = old_chunk
            finally:
                sys.argv = argv

            sha_a = hashlib.sha256(out_a.read_bytes()).hexdigest()
            sha_b = hashlib.sha256(out_b.read_bytes()).hexdigest()
            self.assertEqual(sha_a, sha_b)

            rm = gguf.GGUFReader(str(mtp_out))
            mmeta = {k: f.contents() for k, f in rm.fields.items()}
            self.assertEqual(mmeta["qwen4exp.block_count"], 1)
            self.assertEqual(list(mmeta["qwen4exp.attention.compress_ratios"]), [4])
            self.assertEqual(list(mmeta["qwen4exp.attention.recurrent_layers"]), [1])
            mt = {x.name: x for x in rm.tensors}
            self.assertEqual(list(mt.keys()), ["blk.2.mtp.weight"])
            np.testing.assert_array_equal(np.asarray(mt["blk.2.mtp.weight"].data), vals["blk.2.mtp.weight"])
            del mt, rm


if __name__ == "__main__":
    unittest.main()
