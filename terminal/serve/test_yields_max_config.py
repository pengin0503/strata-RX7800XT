"""Offline tests for design-origin X26 (#10904 / #10814): STRATA_YIELDS_MAX and BYIELD gating.

No process, socket, localhost bind or GPU: pure config parsing plus real generate_batched
decision helpers over a lightweight in-memory engine stub.
"""

import os
import queue
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

from serve.server import StrataEngine, _yields_max_env

ROOT = Path(__file__).resolve().parents[1]


class YieldsMaxEnvTest(unittest.TestCase):
    def test_parsing_table(self):
        cases = {
            None: 2, "": 2, "   ": 2, "abc": 2, "2.5": 2,
            "-1": 2, "-99": 2, "0": 0, "1": 1, "2": 2, "4": 4,
            " 3 ": 3, "+2": 2,
        }
        for raw, want in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(_yields_max_env(raw), want)

    def test_env_at_import_reaches_class_default(self):
        env = dict(os.environ)
        for value, want in (("0", 0), ("3", 3), ("-4", 2), ("bogus", 2)):
            with self.subTest(value=value):
                env["STRATA_YIELDS_MAX"] = value
                out = subprocess.check_output(
                    [sys.executable, "-B", "-c",
                     "from serve.server import StrataEngine; print(StrataEngine.YIELDS_MAX)"],
                    cwd=str(ROOT), env=env, text=True,
                ).strip()
                self.assertEqual(out, str(want))


class StubEngine:
    """Only the attributes generate_batched's solo-path yield decision touches."""

    class _Ctl:
        def acquire(self, timeout=None):
            return True

        def release(self):
            pass

    def __init__(self, yields_max=2, supports_byield=True, short_waiter=True):
        self.YIELDS_MAX = yields_max
        self.gen = 1
        self.last = {"finish": "stop"}
        self.progress, self.progress_ms, self.reused = None, 0, 0
        self.slot_cv = threading.Condition()
        self.waiting = 1 if short_waiter else 0
        self.wait_lens = [[32, time.monotonic(), False, None, threading.Event()]] if short_waiter else []
        self.slot_busy = [False, False]
        self.slot_claims = set()
        self.slot_releasing = set()
        self.slot_held = [[], []]
        self.slot_prompt = [[], []]
        self.slot_used = [0.0, 0.0]
        self.slot_live = [None, None]
        self.slot_order = [0, 1]
        self.slot_groups = 1
        self.slot_group = [0, 1]
        self.lines = queue.Queue()
        self.slot_q = [queue.Queue(), queue.Queue()]
        self.ctl = self._Ctl()
        self._yielded = None
        self._ctl_erred = True   # test stops the fake control loop before any DONE: skip the real drain
        self.ctl_epoch = 0
        self.admitting = 0
        self.OWN_SLOT_WAIT_S = 5.0
        self.muse_engine = False
        self.info = {}
        self.inkling_engine = False
        self.batch = 2
        self.slot_read = False
        self.sent = []
        self.supports_byield = supports_byield

    def alive(self):
        return True

    # Use the production sampling wire contract; the queue stub replaces only
    # transport, not the capability negotiation.
    sampling_keys = staticmethod(StrataEngine.sampling_keys)
    _negotiated_sampling_keys = StrataEngine._negotiated_sampling_keys

    def pen_from_key(self, *args, **kwargs):
        return ""

    def _take_control(self, cancel, plen, **kwargs):
        if False:
            yield None
        return True

    def _release_preslot(self, cancel):
        pass

    def _supports_byield(self):
        return self.supports_byield and StrataEngine._supports_byield(self)

    def _is_glimmer_engine(self):
        return StrataEngine._is_glimmer_engine(self)

    def _shorter_waiting(self, plen, **kwargs):
        return StrataEngine._shorter_waiting(self, plen, **kwargs)

    def _may_yield(self, plen, yields, **kwargs):
        return StrataEngine._may_yield(self, plen, yields, **kwargs)

    def _reads_in_slot(self, slot, prompt):
        return len(prompt)  # no prefixes in this protocol stub

    def pick_slot(self, prompt, patience_until=None):
        return 0 if not self.slot_busy[0] else None

    def _send(self, line):
        self.sent.append(line)

    def _send_for(self, born, line):
        self.sent.append(line)

    def _drain_control(self, want, born=None, lines_q=None):
        return f"{want} 0 32768 1.0 0.0 cancel 0 0 0"

    def _control(self, cancel, arrived, **kwargs):
        for _ in range(6):
            yield None
        raise _StopControl()


class _StopControl(Exception):
    pass


class YieldGateTest(unittest.TestCase):
    def test_cap_is_per_request_across_legs(self):
        e = StubEngine(yields_max=2)
        self.assertTrue(e._may_yield(32768, 0))
        self.assertTrue(e._may_yield(32768, 1))
        self.assertFalse(e._may_yield(32768, 2))
        self.assertFalse(e._may_yield(32768, 3))

    def test_zero_disables_without_changing_other_gates(self):
        e = StubEngine(yields_max=0)
        for yields in (0, 1, 5):
            self.assertFalse(e._may_yield(32768, yields))

    def test_engine_without_byield_embeddings_and_reserved_slot(self):
        for kwargs in ({"supports_byield": False},):
            e = StubEngine(**kwargs)
            self.assertFalse(e._may_yield(32768, 0))
        e = StubEngine()
        self.assertFalse(e._may_yield(32768, 0, embeddings=[1, 2, 3]))
        self.assertFalse(e._may_yield(32768, 0, already_reserved=True))
        e.wait_lens = []
        self.assertFalse(e._may_yield(32768, 0))

    def test_real_generate_batched_honours_yields_max(self):
        cancel = threading.Event()
        # 0: no BYIELD ever; 2: first heartbeat reserves a slot and sends one BYIELD,
        # subsequent heartbeats are blocked by already_reserved (same request cap).
        for cap, want_byields in ((0, 0), (2, 1)):
            with self.subTest(cap=cap):
                e = StubEngine(yields_max=cap)
                with self.assertRaises(_StopControl):
                    list(StrataEngine.generate_batched(e, [7] * 32768, 1, {}, cancel))
                self.assertEqual([x for x in e.sent if x.startswith("BYIELD ")],
                                 ["BYIELD 0"] * want_byields)


if __name__ == "__main__":
    unittest.main()
