"""Offline tests for design-origin X25 (#11324 / #11411): unread-token queue estimate.

Default-OFF opt-in (STRATA_SERVE_WAIT_UNREAD_TOKENS=1).  No process, socket, localhost
bind or GPU: real StrataEngine scheduling helpers over an in-memory engine stub.
"""

import os
import queue
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import serve.server as S

ROOT = Path(__file__).resolve().parents[1]


class StubEngine:
    """Minimal engine state for _slot_prefix / _wait_unread_tokens / _take_control."""

    BRANCH_BOUNDARY_MIN = S.StrataEngine.BRANCH_BOUNDARY_MIN
    TURN_ID = S.StrataEngine.TURN_ID
    _SLOT_BLOCK = S.StrataEngine._SLOT_BLOCK
    YIELDS_MAX = 2

    def __init__(self, held=None, busy=None, inkling_engine=False):
        self.gen = 7
        self.slot_cv = threading.Condition()
        self.waiting = 0
        self.wait_lens = []
        self.arrivals = []
        self.ctl_epoch = 0
        self.slot_held = [list(x) for x in (held or [[], []])]
        self.slot_busy = list(busy or [False, False])
        self.slot_prompt = [[], []]
        self.slot_used = [0.0, 0.0]
        self.slot_live = [None, None]
        self.slot_claims = set()
        self.slot_releasing = set()
        self.slot_order = [0, 1]
        self.slot_groups = 1
        self.slot_group = [0, 1]
        self.lines = queue.Queue()
        self.slot_q = [queue.Queue(), queue.Queue()]
        self.progress = None
        self.progress_ms = 0
        self.reused = 0
        self.muse_engine = False
        self.info = {}
        self.inkling_engine = inkling_engine
        self.tail_role_token = -1
        self.batch = 2
        self.slot_read = False
        self.sent = []
        self.seen = []
        self.ctl = self._Ctl(self)

    class _Ctl:
        def __init__(self, owner):
            self.owner = owner

        def acquire(self, timeout=None):
            with self.owner.slot_cv:
                self.owner.seen = [list(e) for e in self.owner.wait_lens]
            if self.owner.stop_on_acquire:
                self.owner.cancel.set()
            return True

        def release(self):
            pass

    def set_control(self, cancel):
        self.cancel = cancel
        self.stop_on_acquire = True

    def alive(self):
        return True

    # Use the production sampling wire contract; the queue stub replaces only
    # transport, not the capability negotiation.
    sampling_keys = staticmethod(S.StrataEngine.sampling_keys)
    _negotiated_sampling_keys = S.StrataEngine._negotiated_sampling_keys

    def pen_from_key(self, *args, **kwargs):
        return ""

    def _supports_byield(self):
        return S.StrataEngine._supports_byield(self)

    def _is_glimmer_engine(self):
        return S.StrataEngine._is_glimmer_engine(self)

    def _matching_tokens(self, a, b, limit):
        return S.StrataEngine._matching_tokens(self, a, b, limit)

    def _last_turn(self, held, start, stop):
        return S.StrataEngine._last_turn(self, held, start, stop)

    def _slot_prefix(self, b, prompt, agreed):
        return S.StrataEngine._slot_prefix(self, b, prompt, agreed)

    def _wait_unread_tokens(self, plen, prompt, cancel):
        return S.StrataEngine._wait_unread_tokens(self, plen, prompt, cancel)

    def _runner_read(self, plen):
        return S.StrataEngine._runner_read(self, plen)

    def _shorter_waiting(self, plen, **kwargs):
        return S.StrataEngine._shorter_waiting(self, plen, **kwargs)

    def _may_yield(self, plen, yields, **kwargs):
        return S.StrataEngine._may_yield(self, plen, yields, **kwargs)

    def _take_control(self, cancel, plen, after_epoch=None, new=False, prompt=None, text_ids=None):
        return (yield from S.StrataEngine._take_control(
            self, cancel, plen, after_epoch=after_epoch, new=new, prompt=prompt, text_ids=text_ids))

    def _release_preslot(self, cancel):
        pass

    def pick_slot(self, prompt, patience_until=None):
        return 0 if not self.slot_busy[0] else None

    def _send(self, line):
        self.sent.append(line)

    def _send_for(self, born, line):
        self.sent.append(line)

    def _control(self, cancel, arrived, **kwargs):
        if False:
            yield None

    def _drain_control(self, want, born=None, lines_q=None):
        return f"{want} 0 32768 1.0 0.0 cancel 0 0 0"


class WaitUnreadConfigTest(unittest.TestCase):
    def test_opt_in_env_flag(self):
        env = dict(os.environ)
        env.pop("STRATA_SERVE_WAIT_UNREAD_TOKENS", None)
        out = subprocess.check_output(
            [sys.executable, "-B", "-c", "import serve.server as s; print(s.WAIT_UNREAD_TOKENS)"],
            cwd=str(ROOT), env=env, text=True).strip()
        self.assertEqual(out, "False")
        env["STRATA_SERVE_WAIT_UNREAD_TOKENS"] = "1"
        out = subprocess.check_output(
            [sys.executable, "-B", "-c", "import serve.server as s; print(s.WAIT_UNREAD_TOKENS)"],
            cwd=str(ROOT), env=env, text=True).strip()
        self.assertEqual(out, "True")

    def test_estimate_uses_only_free_slot_prefix(self):
        held = [[11] * 2048, [22] * 4096]   # slot 0: 2,048 shared; slot 1: disjoint
        prompt = [11] * 32768
        cancel = threading.Event()
        e = StubEngine(held=held)
        with mock.patch.object(S, "WAIT_UNREAD_TOKENS", True):
            # slot 0 free -> 2048 cached -> 30720 unread
            self.assertEqual(e._wait_unread_tokens(32768, prompt, cancel), 32768 - 2048)
            # slot 0 busy, slot 1 holds no prefix -> full length
            e.slot_busy[0] = True
            self.assertEqual(e._wait_unread_tokens(32768, prompt, cancel), 32768)
        # _slot_prefix's valid-prefix rule: held shorter than prompt by one token -> 1 unread
        e.slot_busy[0] = False
        e.slot_held[0] = [11] * 32767
        with mock.patch.object(S, "WAIT_UNREAD_TOKENS", True):
            self.assertEqual(e._wait_unread_tokens(32768, prompt, cancel), 1)

    def test_real_inkling_prompt_table_not_dictionary_pairs(self):
        e = StubEngine(held=[[1, 2, 8, 8], []], inkling_engine=True)
        e.slot_prompt = [[1, 2, 7], []]
        self.assertEqual(e._wait_unread_tokens(4, [1, 2, 9, 10], threading.Event()), 2)

    def test_perfect_first_prefix_does_not_walk_all_histories(self):
        e = StubEngine(held=[[1, 2, 3], [1, 2, 3]])
        # Snapshot must be a vector of published references, not O(tokens)
        # clones. Comparisons run after the lock, and stop at the exact maximum.
        class PinnedList(list):
            def __iter__(self):
                raise AssertionError("copied a published history")
        e.slot_held[0] = PinnedList(e.slot_held[0])
        with mock.patch.object(e, "_matching_tokens", wraps=e._matching_tokens) as f:
            self.assertEqual(e._wait_unread_tokens(4, [1, 2, 3, 4], threading.Event()), 1)
            self.assertEqual(f.call_count, 1)

    def test_generation_change_during_comparison_discards_scheduling_hint(self):
        e = StubEngine(held=[[1, 2, 3], []])
        def compare(*_):
            e.gen += 1
            return 3
        with mock.patch.object(e, "_matching_tokens", side_effect=compare):
            self.assertEqual(e._wait_unread_tokens(4, [1, 2, 3, 4], threading.Event()), 4)

    def test_estimate_falls_back_for_images_cancel_and_stale_generation(self):
        cancel = threading.Event()
        e = StubEngine(held=[[11] * 2048, []], busy=[False, False])
        with mock.patch.object(S, "WAIT_UNREAD_TOKENS", True):
            self.assertEqual(e._wait_unread_tokens(32768, None, cancel), 32768)
            cancel.set()
            self.assertEqual(e._wait_unread_tokens(32768, [11] * 32768, cancel), 32768)
            cancel.clear()
            cancel._strata_wait_gen = e.gen - 1
            self.assertEqual(e._wait_unread_tokens(32768, [11] * 32768, cancel), 32768)

    def test_shorter_waiting_uses_unread_and_progress_with_generation_guard(self):
        e = StubEngine()
        e.wait_lens = [[32768, time.monotonic(), False, None, threading.Event(), 2048, e.gen]]
        with mock.patch.object(S, "WAIT_UNREAD_TOKENS", False):
            self.assertFalse(e._shorter_waiting(32768))  # legacy: full length
        with mock.patch.object(S, "WAIT_UNREAD_TOKENS", True):
            self.assertTrue(e._shorter_waiting(32768))             # 2048*2 <= 32768
            e.progress = (32257, 32768)                            # 511 left: 2048*2 > 511
            self.assertFalse(e._shorter_waiting(32768))
            e.progress = None
            e.wait_lens[0][6] = e.gen - 1                          # stale generation -> full length
            self.assertFalse(e._shorter_waiting(32768))
            e.wait_lens[0] = [32768, time.monotonic(), False, None, threading.Event(), 511, e.gen]
            self.assertTrue(e._shorter_waiting(32768))             # 511*2 <= 32768

    def test_runner_read_requires_matching_prompt_total(self):
        e = StubEngine()
        with mock.patch.object(S, "WAIT_UNREAD_TOKENS", True):
            self.assertEqual(e._runner_read(32768), 0)
            e.progress = (1000, 32767)   # a different prompt's PP line
            self.assertEqual(e._runner_read(32768), 0)
            e.progress = (1000, 32768)
            self.assertEqual(e._runner_read(32768), 1000)
        with mock.patch.object(S, "WAIT_UNREAD_TOKENS", False):
            self.assertEqual(e._runner_read(32768), 0)

    def test_real_take_control_registers_estimate_without_changing_full_length(self):
        cancel = threading.Event()
        e = StubEngine(held=[[11] * 2048, []], busy=[False, False])
        e.set_control(cancel)
        e._ctl_erred = True
        prompt = [11] * 32768
        with mock.patch.object(S, "WAIT_UNREAD_TOKENS", True):
            list(S.StrataEngine.generate_batched(e, prompt, 1, {}, cancel))
        self.assertEqual(len(e.seen), 1)
        entry = e.seen[0]
        self.assertEqual(entry[0], 32768)
        self.assertEqual(entry[2], True)
        self.assertEqual(entry[3], prompt)
        self.assertEqual(entry[5], 32768 - 2048)
        self.assertEqual(entry[6], e.gen)
        # _admit_next still orders by full length and arrival, not by the estimate
        other = [32, time.monotonic() + 1, True, [9] * 32, threading.Event(), 32, e.gen]
        e.wait_lens.append(other)
        self.assertIs(S.StrataEngine._admit_next(e), other)

    def test_flag_off_keeps_legacy_wait_entry(self):
        cancel = threading.Event()
        e = StubEngine(held=[[11] * 2048, []], busy=[False, False])
        e.set_control(cancel)
        e._ctl_erred = True
        prompt = [11] * 32768
        with mock.patch.object(S, "WAIT_UNREAD_TOKENS", False):
            list(S.StrataEngine.generate_batched(e, prompt, 1, {}, cancel))
        self.assertEqual(len(e.seen), 1)
        self.assertEqual(e.seen[0][5], 32768)
        self.assertIsNone(e.seen[0][3])


if __name__ == "__main__":
    unittest.main()
