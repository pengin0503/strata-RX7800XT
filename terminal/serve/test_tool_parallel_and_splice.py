# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""Comprehensive unit tests for parallel tool dispatch (serve.tool_parallel),
tool parameter deduplication (serve.frontend), and multimodal vision token splice
sidecar alignment (serve.vision_splice).
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import tool_parallel, vision_splice  # noqa: E402
from serve.frontend import OutputParser, parse_tool_call  # noqa: E402


@dataclass
class FakeCall:
    name: str
    arguments: dict | str


class FakeHub:
    """Minimal hub implementing lane() and call() for testing tool_parallel."""

    def __init__(self, lane_map=None, handler=None):
        self.lane_map = lane_map or {}
        self.handler = handler
        self.invocations: list[tuple[str, dict]] = []
        self.lock = threading.Lock()

    def lane(self, name: str, args: dict):
        entry = self.lane_map.get(name)
        if callable(entry):
            return entry(args)
        if entry is not None:
            return entry
        return ("gpu0", args.get("model", "flux"), False)

    def call(self, name: str, args: dict, cancel: tool_parallel.Cancel):
        with self.lock:
            self.invocations.append((name, dict(args)))
        if self.handler is not None:
            return self.handler(name, args, cancel)
        n = args.get("_n")
        if n:
            return {
                "ok": True,
                "text": f"batch:{n}",
                "split": [{"ok": True, "text": f"img:{k}", "images": [f"i{k}.png"]} for k in range(n)],
            }
        return {"ok": True, "text": f"done:{name}", "images": []}


def _make_sve_bytes(nx: int, ny: int, dim: int, *, magic: bytes = b"SVE1", n_override: int | None = None,
                    fill: float = 1.25) -> bytes:
    n = nx * ny if n_override is None else n_override
    hdr = struct.pack("<4s4i", magic, n, nx, ny, dim)
    count = max(0, n * dim)
    payload = struct.pack(f"<{count}f", *(fill + (i % 7) * 0.125 for i in range(count)))
    return hdr + payload


# ---------------------------------------------------------------------------
# 1. Parallel tool dispatch, planning, lane scheduling, and error isolation
# ---------------------------------------------------------------------------

class ToolParallelPlanAndLanes(unittest.TestCase):
    def test_args_parsing_handles_dict_json_and_invalid_strings(self):
        self.assertEqual(tool_parallel._args(FakeCall("a", {"k": 1})), {"k": 1})
        self.assertEqual(tool_parallel._args(FakeCall("a", '{"k": 2}')), {"k": 2})
        self.assertEqual(tool_parallel._args(FakeCall("a", "")), {})
        self.assertEqual(tool_parallel._args(FakeCall("a", "{bad json")), {})
        self.assertEqual(tool_parallel._args(FakeCall("a", "[1, 2, 3]")), {})

    def test_merge_generate_image_unseeded_and_consecutive_seeds(self):
        hub = FakeHub()
        calls = [
            (0, FakeCall("generate_image", {"prompt": "cat", "step": 1})),
            (1, FakeCall("generate_image", {"prompt": "cat", "step": 2, "plan": "p1"})),
            (2, FakeCall("generate_image", {"prompt": "dog", "seed": 100})),
            (3, FakeCall("generate_image", {"prompt": "dog", "seed": 101})),
            (4, FakeCall("generate_image", {"prompt": "dog", "seed": 102})),
        ]
        tasks = tool_parallel.plan(calls, hub)
        self.assertEqual(len(tasks), 2)
        self.assertEqual([i for i, _ in tasks[0].calls], [0, 1])
        self.assertEqual([i for i, _ in tasks[1].calls], [2, 3, 4])

    def test_no_merge_for_non_consecutive_seeds_different_groups_or_now_lane(self):
        hub = FakeHub(lane_map={
            "generate_image": lambda a: ("now" if a.get("fast") else "gpu0", "flux", False),
            "upscale": ("gpu0", "esrgan", False),
        })
        calls = [
            (0, FakeCall("generate_image", {"prompt": "x", "seed": 10})),
            (1, FakeCall("generate_image", {"prompt": "x", "seed": 12})),      # gap in seed
            (2, FakeCall("generate_image", {"prompt": "y", "group": "g1"})),
            (3, FakeCall("generate_image", {"prompt": "y", "group": "g2"})),   # different group
            (4, FakeCall("generate_image", {"prompt": "z", "fast": True})),
            (5, FakeCall("generate_image", {"prompt": "z", "fast": True})),    # lane == "now"
            (6, FakeCall("upscale", {"img": "a.png"})),
            (7, FakeCall("upscale", {"img": "a.png"})),                        # not generate_image
        ]
        tasks = tool_parallel.plan(calls, hub)
        self.assertEqual(len(tasks), 8)

    def test_text_gpu_lending_balances_models_and_keeps_same_model_together(self):
        hub = FakeHub(lane_map={
            "generate_image": lambda a: ("gpu0", a["model"], a.get("lend", True)),
        })
        calls = [
            (0, FakeCall("generate_image", {"prompt": "a", "model": "m1"})),
            (1, FakeCall("generate_image", {"prompt": "b", "model": "m2"})),
            (2, FakeCall("generate_image", {"prompt": "c", "model": "m1"})),
            (3, FakeCall("generate_image", {"prompt": "d", "model": "m2"})),
        ]
        tasks = tool_parallel.plan(calls, hub)
        by_model: dict[str, set[str]] = {}
        for t in tasks:
            by_model.setdefault(t.model, set()).add(t.lane)
        self.assertEqual(by_model["m1"], {"gpu0"})
        self.assertEqual(by_model["m2"], {tool_parallel.LENT})

    def test_text_gpu_lending_skipped_for_single_gpu_job_or_non_lendable_model(self):
        hub_single = FakeHub(lane_map={"generate_image": ("gpu0", "m1", True)})
        single = tool_parallel.plan([(0, FakeCall("generate_image", {"prompt": "only"}))], hub_single)
        self.assertEqual(single[0].lane, "gpu0")

        hub_mixed = FakeHub(lane_map={
            "generate_image": lambda a: ("gpu0", a["model"], a["lend"]),
        })
        calls = [
            (0, FakeCall("generate_image", {"prompt": "a", "model": "m1", "lend": True})),
            (1, FakeCall("generate_image", {"prompt": "b", "model": "m2", "lend": True})),
            (2, FakeCall("generate_image", {"prompt": "c", "model": "m2", "lend": False})),
        ]
        tasks = tool_parallel.plan(calls, hub_mixed)
        # m2 has one non-lendable job, so all m2 jobs stay on gpu0
        self.assertTrue(all(t.lane == "gpu0" for t in tasks if t.model == "m2"))

    def test_lanes_clusters_same_model_in_first_seen_order_and_excludes_now(self):
        t0 = tool_parallel.Task([(0, FakeCall("g", {}))], "g", {}, "now", "cpu")
        t1 = tool_parallel.Task([(1, FakeCall("g", {}))], "g", {}, "gpu0", "modelA")
        t2 = tool_parallel.Task([(2, FakeCall("g", {}))], "g", {}, "gpu0", "modelB")
        t3 = tool_parallel.Task([(3, FakeCall("g", {}))], "g", {}, "gpu0", "modelA")
        t4 = tool_parallel.Task([(4, FakeCall("g", {}))], "g", {}, "gpu0", "modelC")
        t5 = tool_parallel.Task([(5, FakeCall("g", {}))], "g", {}, "gpu0", "modelB")

        grouped = tool_parallel.lanes([t0, t1, t2, t3, t4, t5])
        self.assertNotIn("now", grouped)
        self.assertEqual([t.calls[0][0] for t in grouped["gpu0"]], [1, 3, 2, 5, 4])


class ToolParallelExecutionAndIsolation(unittest.TestCase):
    def test_cancel_parent_propagation_and_wait(self):
        root = tool_parallel.Cancel()
        child = tool_parallel.Cancel(root)
        self.assertFalse(child.is_set())
        self.assertFalse(child.wait(timeout=0.06))

        def trigger():
            time.sleep(0.05)
            root.set()

        th = threading.Thread(target=trigger, daemon=True)
        th.start()
        self.assertTrue(child.wait(timeout=1.0))
        self.assertTrue(child.is_set())
        th.join(timeout=1.0)

    def test_parallel_lanes_run_concurrently_and_merged_results_split_in_order(self):
        both_entered = threading.Barrier(2, timeout=2.0)

        def handler(name, args, cancel):
            if name == "resize":
                both_entered.wait()
                return {"ok": True, "text": "resized", "images": []}
            if name == "generate_image":
                both_entered.wait()
                n = args["_n"]
                return {
                    "ok": True,
                    "text": "batch",
                    "split": [{"ok": True, "text": f"gen-{k}", "images": [f"{k}.png"]} for k in range(n)],
                }
            return {"ok": True, "text": "other", "images": []}

        hub = FakeHub(
            lane_map={
                "resize": ("now", "", False),
                "generate_image": ("gpu0", "flux", False),
            },
            handler=handler,
        )
        calls = [
            (0, FakeCall("resize", {"w": 512})),
            (1, FakeCall("generate_image", {"prompt": "mountain", "seed": 1})),
            (2, FakeCall("generate_image", {"prompt": "mountain", "seed": 2})),
        ]
        runner = tool_parallel.Runner(hub, calls, tool_parallel.Cancel())
        runner.start()
        runner.join(timeout=3.0)
        self.assertFalse(runner.alive())

        self.assertEqual(runner.results[0]["text"], "resized")
        self.assertEqual(runner.results[1]["text"], "gen-0")
        self.assertEqual(runner.results[2]["text"], "gen-1")

        events = runner.take()
        starts = {ev[1] for ev in events if ev[0] == "start"}
        dones = {ev[1] for ev in events if ev[0] == "done"}
        self.assertEqual(starts, {0, 1, 2})
        self.assertEqual(dones, {0, 1, 2})
        self.assertEqual(runner.take(), [])

    def test_lent_lane_passes_lend_flag(self):
        hub = FakeHub(lane_map={
            "generate_image": lambda a: ("gpu0", a["model"], True),
        })
        calls = [
            (0, FakeCall("generate_image", {"prompt": "a", "model": "m1"})),
            (1, FakeCall("generate_image", {"prompt": "b", "model": "m2"})),
        ]
        runner = tool_parallel.Runner(hub, calls, tool_parallel.Cancel())
        runner.start()
        runner.join(timeout=2.0)
        by_model = {args["model"]: args for _, args in hub.invocations}
        self.assertNotIn("_lend", by_model["m1"])
        self.assertTrue(by_model["m2"].get("_lend"))

    def test_exception_isolation_does_not_abort_other_calls(self):
        def handler(name, args, cancel):
            if args.get("boom"):
                raise RuntimeError("cuda oom")
            return {"ok": True, "text": f"ok:{args['id']}", "images": []}

        hub = FakeHub(
            lane_map={
                "step_a": ("gpu0", "m1", False),
                "step_b": ("now", "", False),
            },
            handler=handler,
        )
        calls = [
            (0, FakeCall("step_a", {"id": 0, "boom": True})),
            (1, FakeCall("step_a", {"id": 1})),
            (2, FakeCall("step_b", {"id": 2})),
        ]
        runner = tool_parallel.Runner(hub, calls, tool_parallel.Cancel())
        runner.start()
        runner.join(timeout=2.0)

        self.assertFalse(runner.results[0]["ok"])
        self.assertIn("cuda oom", runner.results[0]["text"])
        self.assertTrue(runner.results[1]["ok"])
        self.assertEqual(runner.results[1]["text"], "ok:1")
        self.assertTrue(runner.results[2]["ok"])
        self.assertEqual(runner.results[2]["text"], "ok:2")

    def test_group_failure_skips_pending_and_cancels_running_peer_while_other_group_succeeds(self):
        peer_started = threading.Event()
        peer_cancelled = threading.Event()

        def handler(name, args, cancel):
            role = args["role"]
            if role == "fail_first":
                peer_started.wait(timeout=2.0)
                return {"ok": False, "text": "error: render failed", "images": []}
            if role == "peer_running":
                peer_started.set()
                if cancel.wait(timeout=2.0):
                    peer_cancelled.set()
                    return {"ok": False, "text": "cancelled", "images": []}
                return {"ok": True, "text": "finished_uninterrupted", "images": []}
            return {"ok": True, "text": f"ok:{role}", "images": []}

        hub = FakeHub(
            lane_map={
                "gpu_job": ("gpu0", "m1", False),
                "now_job": ("now", "", False),
            },
            handler=handler,
        )
        calls = [
            (0, FakeCall("gpu_job", {"role": "fail_first", "group": "g1"})),
            (1, FakeCall("gpu_job", {"role": "pending_g1", "group": "g1"})),
            (2, FakeCall("now_job", {"role": "peer_running", "group": "g1"})),
            (3, FakeCall("gpu_job", {"role": "other_group", "group": "g2"})),
            (4, FakeCall("gpu_job", {"role": "ungrouped"})),
        ]
        runner = tool_parallel.Runner(hub, calls, tool_parallel.Cancel())
        runner.start()
        runner.join(timeout=3.0)

        self.assertTrue(peer_cancelled.is_set())
        self.assertTrue(runner.results[1].get("skipped"))
        self.assertIn("gpu_job in its group failed", runner.results[1]["text"])
        self.assertTrue(runner.results[3]["ok"])
        self.assertEqual(runner.results[3]["text"], "ok:other_group")
        self.assertTrue(runner.results[4]["ok"])
        self.assertEqual(runner.results[4]["text"], "ok:ungrouped")

    def test_downloading_response_does_not_cancel_group(self):
        def handler(name, args, cancel):
            if args["idx"] == 0:
                return {"ok": False, "text": "downloading weights...", "images": []}
            return {"ok": True, "text": "second_ran", "images": []}

        hub = FakeHub(handler=handler)
        calls = [
            (0, FakeCall("tool_x", {"idx": 0, "group": "dl"})),
            (1, FakeCall("tool_x", {"idx": 1, "group": "dl"})),
        ]
        runner = tool_parallel.Runner(hub, calls, tool_parallel.Cancel())
        runner.start()
        runner.join(timeout=2.0)

        self.assertTrue(runner.results[1]["ok"])
        self.assertEqual(runner.results[1]["text"], "second_ran")

    def test_request_cancel_skips_unstarted_tasks(self):
        cancel = tool_parallel.Cancel()
        cancel.set()
        hub = FakeHub()
        calls = [
            (0, FakeCall("generate_image", {"prompt": "a"})),
            (1, FakeCall("generate_image", {"prompt": "b"})),
        ]
        runner = tool_parallel.Runner(hub, calls, cancel)
        runner.start()
        runner.join(timeout=2.0)

        self.assertEqual(hub.invocations, [])
        for idx in (0, 1):
            self.assertTrue(runner.results[idx].get("skipped"))
            self.assertIn("the request was stopped", runner.results[idx]["text"])

    def test_split_mismatch_falls_back_to_whole_result(self):
        hub = FakeHub(handler=lambda n, a, c: {"ok": True, "text": "fallback", "split": [{"ok": True}]})
        calls = [
            (0, FakeCall("generate_image", {"prompt": "same"})),
            (1, FakeCall("generate_image", {"prompt": "same"})),
        ]
        runner = tool_parallel.Runner(hub, calls, tool_parallel.Cancel())
        runner.start()
        runner.join(timeout=2.0)
        self.assertEqual(runner.results[0]["text"], "fallback")
        self.assertEqual(runner.results[1]["text"], "fallback")


# ---------------------------------------------------------------------------
# 2. Tool parameter deduplication (ported from XeStrata test_tool_dedup.py)
# ---------------------------------------------------------------------------

DEDUP_TOOL = {
    "name": "fit",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "bounds": {"type": "array"},
            "dry_run": {"type": "boolean"},
            "timeout": {"type": "integer"},
            "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "count": {"type": "integer"},
        },
    },
}


class RepeatedParameters(unittest.TestCase):
    def body(self, *pairs):
        return (
            "<function=fit>\n"
            + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in pairs)
            + "</function>"
        )

    def test_a_rewrite_further_down_the_call_uses_the_later_value(self):
        body = self.body(
            ("bounds", "[1, 2]"),
            ("path", "curve.dat"),
            ("bounds", "[10, 20]"),
            ("timeout", "5"),
            ("timeout", "7"),
        )
        want = {"path": "curve.dat", "bounds": [10, 20], "timeout": 7}
        self.assertEqual(parse_tool_call(body, DEDUP_TOOL).arguments, want)
        for step in (1, 7, 10_000):
            events = self.events(body, step)
            calls = [e.call for e in events if e.kind == "tool_call"]
            self.assertEqual(len(calls), 1, events)
            self.assertEqual(calls[0].arguments, want)
            streamed = "".join(e.text for e in events if e.kind == "tool_args")
            self.assertEqual(streamed.count('"bounds"'), 1, streamed)
            self.assertEqual(streamed.count('"timeout"'), 1, streamed)
            self.assertEqual(json.loads(streamed), want)

    def test_null_empty_and_false(self):
        body = self.body(("limit", "None"), ("dry_run", "false"), ("count", "0"), ("bounds", ""))
        want = {"limit": None, "dry_run": False, "count": 0}
        self.assertEqual(parse_tool_call(body, DEDUP_TOOL).arguments, want)
        for step in (1, 5, 10_000):
            events = self.events(body, step)
            streamed = "".join(e.text for e in events if e.kind == "tool_args")
            self.assertEqual(json.loads(streamed), want, streamed)

    def test_a_string_parameter_keeps_its_repeated_value_as_text(self):
        body = self.body(("path", "one"), ("path", "two"))
        self.assertEqual(
            parse_tool_call(body, DEDUP_TOOL).arguments,
            {"path": "one\n</parameter>\n<parameter=path>\ntwo"},
        )

    def test_without_a_schema_none_stays_text(self):
        call = parse_tool_call("<function=other>\n<parameter=x>\nNone\n</parameter>\n</function>", None)
        self.assertEqual(call.arguments, {"x": "None"})

    def events(self, body: str, step: int):
        text = "</think>\n\n<tool_call>\n" + body + "\n</tool_call>"
        parser = OutputParser(thinking=True, tools=[DEDUP_TOOL], stream_tools=True, recover=True)
        events = []
        for i in range(0, len(text), step):
            events += parser.feed(text[i : i + step])
        return events + parser.finish()


# ---------------------------------------------------------------------------
# 3. Multimodal vision token splice alignment (serve.vision_splice.SpliceStore)
# ---------------------------------------------------------------------------

class VisionSpliceStoreTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="strata_splice_")
        self.tmp = Path(self._td.name)
        self.cache_base = self.tmp / "hotcache"

    def tearDown(self):
        self._td.cleanup()

    def test_remember_and_restore_roundtrip_preserves_tokens_and_alignment(self):
        raw = _make_sve_bytes(nx=4, ny=3, dim=8)  # n=12 tokens, size = 20 + 4*12*8 = 404 bytes
        src = self.tmp / "img_alpha.sve"
        src.write_bytes(raw)

        store = vision_splice.SpliceStore(self.cache_base, budget=4096)
        store.remember("branchA", src, tokens=12)

        stored = store.root / "branchA-img_alpha.sve"
        self.assertTrue(stored.is_file())
        self.assertEqual(stored.stat().st_size, len(raw) + 32)
        self.assertEqual(stored.read_bytes()[-32:], hashlib.sha256(raw).digest())

        out = self.tmp / "restored.sve"
        n = store.restore("branchA", "img_alpha", out)
        self.assertEqual(n, 12)
        self.assertEqual(out.read_bytes(), raw)

        # Different scope does not collide
        self.assertEqual(store.restore("branchB", "img_alpha", self.tmp / "miss.sve"), 0)

    def test_rejects_misaligned_grid_bad_magic_token_mismatch_or_truncated_source(self):
        store = vision_splice.SpliceStore(self.cache_base, budget=4096)

        cases = [
            ("bad_magic", _make_sve_bytes(2, 2, 4, magic=b"SVE2"), 4),
            ("grid_mismatch", _make_sve_bytes(2, 3, 4, n_override=5), 5),
            ("zero_dim", struct.pack("<4s4i", b"SVE1", 4, 2, 2, 0), 4),
            ("negative_nx", struct.pack("<4s4i", b"SVE1", 4, -2, -2, 4) + b"\x00" * 64, 4),
            ("token_arg_mismatch", _make_sve_bytes(2, 2, 4), 5),
            ("truncated_payload", _make_sve_bytes(2, 2, 4)[:-4], 4),
            ("extra_trailing_bytes", _make_sve_bytes(2, 2, 4) + b"\x00\x00\x00\x00", 4),
        ]
        for stem, data, tokens in cases:
            src = self.tmp / f"{stem}.sve"
            src.write_bytes(data)
            store.remember("s", src, tokens=tokens)
            self.assertFalse((store.root / f"s-{stem}.sve").exists(), f"unexpectedly stored {stem}")

    def test_restore_forgets_corrupt_digest_truncated_or_over_budget_sidecar(self):
        raw = _make_sve_bytes(2, 2, 4)  # 20 + 64 = 84 bytes (+32 digest = 116)
        src = self.tmp / "pic.sve"
        src.write_bytes(raw)

        store = vision_splice.SpliceStore(self.cache_base, budget=1024)
        store.remember("s", src, tokens=4)
        sidecar = store.root / "s-pic.sve"

        # 1. Corrupt a payload byte
        blob = bytearray(sidecar.read_bytes())
        blob[25] ^= 0xFF
        sidecar.write_bytes(bytes(blob))
        self.assertEqual(store.restore("s", "pic", self.tmp / "out1.sve"), 0)
        self.assertFalse(sidecar.exists())

        # 2. Re-store, then corrupt trailing digest
        store.remember("s", src, tokens=4)
        blob = bytearray(sidecar.read_bytes())
        blob[-1] ^= 0x01
        sidecar.write_bytes(bytes(blob))
        self.assertEqual(store.restore("s", "pic", self.tmp / "out2.sve"), 0)
        self.assertFalse(sidecar.exists())

        # 3. Re-store, then reopen with smaller budget -> forgotten on restore
        store.remember("s", src, tokens=4)
        tiny_store = vision_splice.SpliceStore(self.cache_base, budget=50)
        self.assertEqual(tiny_store.restore("s", "pic", self.tmp / "out3.sve"), 0)
        self.assertFalse(sidecar.exists())

    def test_budget_evicts_oldest_by_mtime_and_respects_lru_touch(self):
        # Each 2x2 dim=4 file is 20 + 64 + 32 = 116 bytes on disk.
        # Budget of 250 bytes holds at most 2 files (232 <= 250 < 348).
        store = vision_splice.SpliceStore(self.cache_base, budget=250)
        raw_a = _make_sve_bytes(2, 2, 4, fill=1.0)
        raw_b = _make_sve_bytes(2, 2, 4, fill=2.0)
        raw_c = _make_sve_bytes(2, 2, 4, fill=3.0)

        for name, data in (("a", raw_a), ("b", raw_b), ("c", raw_c)):
            (self.tmp / f"{name}.sve").write_bytes(data)

        store.remember("s", self.tmp / "a.sve", tokens=4)
        store.remember("s", self.tmp / "b.sve", tokens=4)
        # Set explicit mtimes so 'a' is older than 'b', then restore 'a' to refresh its mtime.
        pa = store.root / "s-a.sve"
        pb = store.root / "s-b.sve"
        os.utime(pa, ns=(1_000_000_000, 1_000_000_000))
        os.utime(pb, ns=(2_000_000_000, 2_000_000_000))
        self.assertEqual(store.restore("s", "a", self.tmp / "refreshed_a.sve"), 4)
        # Ensure 'b' is strictly older than refreshed 'a'
        os.utime(pb, ns=(1_500_000_000, 1_500_000_000))

        # Adding 'c' should evict 'b' (oldest) while keeping 'a' and 'c'
        store.remember("s", self.tmp / "c.sve", tokens=4)
        self.assertTrue(pa.exists())
        self.assertFalse(pb.exists())
        self.assertTrue((store.root / "s-c.sve").exists())

        total = sum(p.stat().st_size for p in store.root.glob("*.sve"))
        self.assertLessEqual(total, 250)

    def test_remember_skips_file_exceeding_budget_and_touches_existing(self):
        raw = _make_sve_bytes(4, 4, 8)  # 20 + 512 + 32 = 564 bytes
        src = self.tmp / "big.sve"
        src.write_bytes(raw)

        small_store = vision_splice.SpliceStore(self.cache_base, budget=200)
        small_store.remember("s", src, tokens=16)
        self.assertFalse((small_store.root / "s-big.sve").exists())

        ok_store = vision_splice.SpliceStore(self.cache_base, budget=1000)
        ok_store.remember("s", src, tokens=16)
        p = ok_store.root / "s-big.sve"
        os.utime(p, ns=(1_000_000_000, 1_000_000_000))
        ok_store.remember("s", src, tokens=16)
        self.assertGreater(p.stat().st_mtime_ns, 1_000_000_000)

    @unittest.skipIf(os.name == "nt", "POSIX directory permission enforcement")
    def test_private_directory_and_non_regular_symlink_rejected(self):
        store = vision_splice.SpliceStore(self.cache_base, budget=1024)
        store.root.mkdir(mode=0o755, parents=True)
        os.chmod(store.root, 0o755)
        src = self.tmp / "p.sve"
        src.write_bytes(_make_sve_bytes(2, 2, 4))

        # World/group-readable directory is refused
        store.remember("s", src, tokens=4)
        self.assertFalse((store.root / "s-p.sve").exists())
        self.assertEqual(store.restore("s", "p", self.tmp / "out.sve"), 0)

        # Fix directory permissions, place a symlink in place of sidecar -> restore refuses symlink
        os.chmod(store.root, 0o700)
        target = self.tmp / "outside.sve"
        target.write_bytes(_make_sve_bytes(2, 2, 4))
        (store.root / "s-link.sve").symlink_to(target)
        self.assertEqual(store.restore("s", "link", self.tmp / "out2.sve"), 0)


if __name__ == "__main__":
    unittest.main()
