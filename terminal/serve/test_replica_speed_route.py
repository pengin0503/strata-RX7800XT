"""Offline tests for design-origin X17 (upstream #8991): speed-weighted replica routing + unclaim.

Default-OFF opt-in (STRATA_REPLICAS_SPEED_ROUTE=1).  In-memory engines only: no sockets,
no localhost bind, no GPU, no full suite.
"""

import os
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

import serve.replicas as R

ROOT = Path(__file__).resolve().parents[1]


class FakeEngine:
    def __init__(self, last=None):
        self.batch = 1
        self.up = True
        self.max_context = 65536
        self.info = {}
        self.last = last if last is not None else {}

    def alive(self):
        return self.up

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        yield 7
        self.last = dict(self.last)        # new DONE for this generation, not old telemetry


class SpeedRouteTest(unittest.TestCase):
    def test_opt_in_env_flag(self):
        env = dict(os.environ)
        env.pop("STRATA_REPLICAS_SPEED_ROUTE", None)
        out = subprocess.check_output(
            [sys.executable, "-B", "-c", "import serve.replicas as r; print(r.SPEED_ROUTE)"],
            cwd=str(ROOT), env=env, text=True).strip()
        self.assertEqual(out, "False")
        env["STRATA_REPLICAS_SPEED_ROUTE"] = "1"
        out = subprocess.check_output(
            [sys.executable, "-B", "-c", "import serve.replicas as r; print(r.SPEED_ROUTE)"],
            cwd=str(ROOT), env=env, text=True).strip()
        self.assertEqual(out, "True")

    def test_unclaim_clears_only_this_replica_past_kept(self):
        r = R.Router(2, cap=100)
        ids = list(range(R.BLOCK * 4))
        r.note(0, ids)
        r.note(1, ids)
        self.assertEqual(r.matched(ids), [R.BLOCK * 4, R.BLOCK * 4])
        r.unclaim(0, ids, kept=R.BLOCK * 2)
        self.assertEqual(r.matched(ids), [R.BLOCK * 2, R.BLOCK * 4])
        r.unclaim(1, ids, kept=R.BLOCK * 10)   # kept past the end: no-op
        self.assertEqual(r.matched(ids), [R.BLOCK * 2, R.BLOCK * 4])

    def test_speed_weighting_only_when_opted_in(self):
        e = R.ReplicaEngine([FakeEngine(), FakeEngine()], load_tokens=3000)
        e.speeds = [500.0, 2000.0]
        ids = [i % 97 for i in range(R.BLOCK * 4)]
        with mock.patch.object(R, "SPEED_ROUTE", False):
            e.speed_route = False
            self.assertEqual([e.route(ids), e.route(ids)], [0, 1])
        e.inflight = [0, 0]
        e.routed = [0, 0]
        with mock.patch.object(R, "SPEED_ROUTE", True):
            e.speed_route = True
            self.assertEqual(e.route(ids), 1)
            e.inflight = [0, 0]
            e.routed = [0, 0]
            self.assertEqual(e.route(ids), 1)

    def test_cache_affinity_still_wins_on_slow_replica(self):
        e = R.ReplicaEngine([FakeEngine(), FakeEngine()], load_tokens=3000)
        e.speed_route = True
        e.speeds = [500.0, 2000.0]
        ids = list(range(R.BLOCK * 80))
        e.router.note(0, ids)
        self.assertEqual(e.route(ids + [1]), 0)     # 5120 cached tokens outweigh 4x speed

    def test_learn_speed_ema_and_exclusions(self):
        e = R.ReplicaEngine([FakeEngine(), FakeEngine()])
        e._learn_speed(0, {"prompt_read": 1000, "prompt_ms": 1000.0, "finish": "stop"})
        self.assertAlmostEqual(e.speeds[0], 1000.0)
        e._learn_speed(0, {"prompt_read": 2000, "prompt_ms": 1000.0, "finish": "stop"})
        self.assertAlmostEqual(e.speeds[0], 1300.0)    # 0.7*1000 + 0.3*2000
        for bad in ({"prompt_read": 1000, "prompt_ms": 1000.0, "finish": "cancel"},
                    {"prompt_read": 0, "prompt_ms": 1000.0, "finish": "stop"},
                    {"prompt_read": 1000, "prompt_ms": float("nan"), "finish": "stop"},
                    None):
            e._learn_speed(0, bad)
        self.assertAlmostEqual(e.speeds[0], 1300.0)
        self.assertIsNone(e.speeds[1])

    def test_generate_learns_speed_and_unclaims_over_claim(self):
        last = {"prompt_read": 4000, "prompt_ms": 1000.0, "finish": "stop", "reused": R.BLOCK}
        a, b = FakeEngine(last), FakeEngine()
        e = R.ReplicaEngine([a, b])
        e.speed_route = True
        ids = list(range(R.BLOCK * 6))
        e.router.note(0, ids)               # router claims 6 blocks reused on replica 0
        list(e.generate(ids, 4, {}, threading.Event())) # let real routing claim the six cached blocks
        self.assertAlmostEqual(e.speeds[0], 4000.0)
        self.assertEqual(e.router.matched(ids)[0], R.BLOCK)   # blocks past 1 unclaimed
        self.assertEqual(e.inflight[0], 0)

    def test_overlapping_generators_keep_separate_reuse_claims(self):
        class Measured(FakeEngine):
            def generate(self, ids, *args, **kw):
                yield 1
                self.last = {"reused": R.BLOCK if ids[0] == 0 else 0,
                             "prompt_ms": 100, "prompt_read": 100, "finish": "stop"}
        e = R.ReplicaEngine([Measured(), FakeEngine()])
        e.speed_route = True
        e.engines[1].up = False
        e.heal = lambda: None
        warm = list(range(4 * R.BLOCK))
        e.router.note(0, warm)
        a = e.generate(warm, 4, {}, threading.Event())
        b = e.generate([99] * (3 * R.BLOCK), 4, {}, threading.Event())
        self.assertEqual(next(a), 1)
        self.assertEqual(next(b), 1)
        self.assertEqual(list(b), [])
        self.assertEqual(list(a), [])
        # The second request's zero reuse claim cannot erase the first one's
        # four-block claim; the actual one-block DONE corrects the estimate.
        self.assertEqual(e.router.matched(warm), [R.BLOCK, 0])
        self.assertEqual(e.inflight, [0, 0])

    def test_no_new_done_does_not_train_with_the_prior_request(self):
        class NoDone(FakeEngine):
            def generate(self, ids, *args, **kw):
                yield 7
        e = R.ReplicaEngine([NoDone({"prompt_ms": 10, "prompt_read": 1000, "reused": 0}), FakeEngine()])
        e.speed_route = True
        ids = list(range(R.BLOCK * 3))
        e.router.note(0, ids)
        self.assertEqual(list(e.generate(ids, 4, {}, threading.Event())), [7])
        self.assertIsNone(e.speeds[0])
        self.assertEqual(e.router.matched(ids), [len(ids), 0])

    def test_complete_hashes_preserved_at_partial_prompt_output_boundary(self):
        for n in (0, 1, R.BLOCK - 1, R.BLOCK, R.BLOCK + 1, 2000):
            for m in (1, R.BLOCK - 1, R.BLOCK + 1):
                class Produced(FakeEngine):
                    def generate(self, ids, *args, **kw):
                        yield from range(m)
                        self.last = {"finish": "stop", "reused": 0}
                ids = list(range(n))
                e = R.ReplicaEngine([Produced(), FakeEngine()])
                with mock.patch.object(e.router, "chain", wraps=e.router.chain) as chain:
                    self.assertEqual(list(e.generate(ids, m, {}, threading.Event())), list(range(m)))
                    lengths = [len(args[0]) for args, kw in chain.call_args_list]
                    self.assertEqual(lengths, [n] + ([n % R.BLOCK + m] if n % R.BLOCK + m >= R.BLOCK else []))
                expected = R.Router(2)
                expected.note(0, ids)
                expected.note(0, ids + list(range(m)))
                self.assertEqual(e.router.blocks, expected.blocks)

    def test_cancelled_generate_does_not_learn_or_unclaim(self):
        last = {"prompt_read": 4000, "prompt_ms": 1000.0, "finish": "cancel", "reused": 0}
        a, b = FakeEngine(last), FakeEngine()
        e = R.ReplicaEngine([a, b])
        e.speed_route = True
        ids = list(range(R.BLOCK * 6))
        e.router.note(0, ids)
        cancel = threading.Event()
        cancel.set()
        list(e.generate(ids, 4, {}, cancel))
        self.assertIsNone(e.speeds[0])
        self.assertEqual(e.router.matched(ids)[0], R.BLOCK * 6)


if __name__ == "__main__":
    unittest.main()
