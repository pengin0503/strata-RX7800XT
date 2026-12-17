#!/usr/bin/env python3
"""Compact invariant tests for serve/replicas.py, split.py, inkling_dialect.py, and inkling_kind.py."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "terminal"))

from serve import inkling_dialect, inkling_kind, replicas, split  # noqa: E402


class TestServeReplicasDialectInvariants(unittest.TestCase):
    def test_replicas_hoisted_constants_and_router(self):
        for name in (
            "_MIXED_BACKENDS", "_MIXED_FORBIDDEN_CFG_KEYS", "_MIXED_FORBIDDEN_ENTRY_KEYS",
            "_TRUTHY_ENV", "_ARENA_INCOMPATIBLE_SET", "_REPLICA_STRIP_KEYS",
        ):
            self.assertIsInstance(getattr(replicas, name), frozenset)
        self.assertIsInstance(replicas.ReplicaEngine.NOT_HERE, frozenset)
        self.assertIsInstance(replicas.ReplicaEngine.PROPAGATE, frozenset)
        self.assertIs(replicas.subprocess, subprocess)

        r = replicas.Router(3, cap=8)
        ids = list(range(192))
        self.assertEqual(r.matched(ids[:32]), [0, 0, 0])
        r.note(0, ids)
        r.note(2, ids[:128])
        self.assertEqual(r.matched(ids), [192, 0, 128])
        r.forget(2)
        self.assertEqual(r.matched(ids), [192, 0, 0])
        r.forget(0)
        self.assertEqual(len(r.blocks), 0)

        cfg = {
            "gpu": [0, 1], "replicas": [{"gpus": [0], "args": ["--x"]}, {"gpus": [1]}],
            "gpu_roles": {"main": 0}, "hip_ordinal": 0, "args": ["--a"], "env": {"A": "1"},
        }
        rc = replicas.replica_cfg(cfg, 0, [0])
        self.assertEqual(rc["gpu"], 0)
        self.assertEqual(rc["args"], ["--a", "--x"])
        for stripped in ("replicas", "gpu_roles", "hip_ordinal"):
            self.assertNotIn(stripped, rc)
        self.assertIn("replicas", cfg)

    def test_split_hoisted_constants_and_checks(self):
        self.assertIsInstance(split.KNOWN_KEYS, frozenset)
        self.assertIsInstance(split._ROLE_STRIP_KEYS, frozenset)
        self.assertIsInstance(split.SplitEngine.NOT_HERE, frozenset)
        self.assertIsInstance(split.SplitEngine.PROPAGATE, frozenset)

        spec = split.split_spec({"split_serve": {"prefill_gpu": 0, "decode_gpu": 1}})
        with self.assertRaises(split.SplitConfigError) as cm:
            split.check_cfg({"args": ["--batch=4", "--layer-split=auto"]}, spec)
        self.assertIn("--layer-split", str(cm.exception))

        cfg = {"split_serve": {"prefill_gpu": 0, "decode_gpu": 1}, "gpu_roles": {"a": 0}, "hip_ordinal": 0, "args": ["--k"]}
        rc = split.role_cfg(cfg, spec, "decode")
        self.assertEqual(rc["gpu"], 1)
        for stripped in ("split_serve", "gpu_roles", "hip_ordinal"):
            self.assertNotIn(stripped, rc)

    def test_inkling_dialect_hoisted_matchers_and_streaming_parity(self):
        for state in ("idle", "header", "think", "think_end", "text_end"):
            tags, tag_set, tag_re, max_tag = inkling_dialect._STATE_MATCHERS[state]
            self.assertIsInstance(tag_set, frozenset)
            self.assertEqual(max_tag, max(len(t) for t in tags))
            self.assertTrue(hasattr(tag_re, "search"))
        self.assertTrue(callable(inkling_dialect._JSON_ENCODE))
        self.assertTrue(callable(inkling_dialect._JSON_ENCODE_ASCII))
        self.assertTrue(callable(inkling_dialect._has_mark))

        payload = "x" * 2048
        raw = (
            f"{inkling_dialect.MSG_MODEL}{inkling_dialect.CONTENT_THINK}"
            f"step 1 {inkling_dialect.END_MSG} quoted{inkling_dialect.END_MSG}"
            f"{inkling_dialect.MSG_MODEL}write{inkling_dialect.CONTENT_TOOL_JSON}"
            + json.dumps({"name": "write", "args": {"body": payload, "tag": "</tool_call>"}})
            + f"{inkling_dialect.END_MSG}"
            f"{inkling_dialect.MSG_MODEL}{inkling_dialect.CONTENT_TEXT}done{inkling_dialect.END_MSG}"
            f"{inkling_dialect.END_SAMPLING}"
        )
        whole = inkling_dialect.translate(raw)
        d = inkling_dialect.InklingDialect()
        streamed = "".join(d.feed(raw[i:i + 7]) for i in range(0, len(raw), 7)) + d.feed("", final=True)
        self.assertEqual(streamed, whole)
        self.assertEqual(d.calls, 1)
        self.assertIn("<\\/tool_call>", whole)

        dt = inkling_dialect.InklingDialect()
        dt.feed_token(inkling_dialect.MSG_MODEL, is_special=True)
        dt.feed_token(inkling_dialect.CONTENT_TEXT, is_special=True)
        out = dt.feed_token(inkling_dialect.END_MSG, is_special=False)
        self.assertEqual(out, [("content", inkling_dialect.END_MSG)])

    def test_inkling_kind_hoisted_tables_and_helpers(self):
        for name in (
            "_DRAFT_OFF_VALUES", "_MODEL_FLAGS", "_DRAFTER_NAMES",
            "_DRAFTER_ASKED", "_NON_CUDA_BACKENDS", "_READER_MODES",
        ):
            self.assertIsInstance(getattr(inkling_kind, name), frozenset)
        self.assertEqual(len(inkling_kind._READ_SEGMENTS), len(inkling_kind.READ_CURVE) - 1)

        for px in (20_000, 100_000, 500_000, 1_200_000, 2_500_000, 4_000_000):
            got = inkling_kind.picture_read_seconds(px)
            mp = px / 1e6
            pts = inkling_kind.READ_CURVE
            if mp <= pts[0][0]:
                exp = pts[0][1] * mp / pts[0][0]
            else:
                exp = None
                for (x0, t0), (x1, t1) in zip(pts, pts[1:]):
                    if mp <= x1:
                        exp = t0 * (mp / x0) ** (math.log(t1 / t0) / math.log(x1 / x0))
                        break
                if exp is None:
                    exp = pts[-1][1] * (mp / pts[-1][0]) ** 2.1
            self.assertAlmostEqual(got, exp, places=12)

        log = "info\r\n[ink] DFlash 2 not loaded: first\r\n[ink] DFlash 2 not loaded: second  \r\nother"
        self.assertEqual(inkling_kind.veto_line(log), "DFlash 2 not loaded: second")
        self.assertEqual(inkling_kind.veto_line("no veto here"), "")
        self.assertEqual(inkling_kind.model_of({"args": ["--foo", "--native", "/m.gguf"]}), "/m.gguf")
        args = ["--a", "1"]
        popped, val = inkling_kind._pop_flag(args, "--missing")
        self.assertIs(popped, args)
        self.assertIsNone(val)


if __name__ == "__main__":
    unittest.main()
