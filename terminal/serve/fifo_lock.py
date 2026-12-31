"""The engine's single turn, first come, first served.

threading.Lock promises no order, and no lock can keep one for a caller whose acquire(timeout=...) runs out: its next try is a
new arrival.  A queued request does that every QUEUE_BEAT_S to send a keep-alive (#1619) and a picture every 0.25 s, so requests
that came later went first (#4271, #9922).
"""
from __future__ import annotations

import bisect
import itertools
import threading
import time


class FifoLock:
    """threading.Lock's methods, but the turn goes to the caller that has waited longest.  `since` (time.perf_counter()) is when
    it began to wait: one that asks again after a timeout passes the same value and so keeps its place.  Only callers inside
    acquire() count, so one that is away sending its keep-alive, or gone for good, holds nobody up."""

    def __init__(self):
        self._changed = threading.Lock()
        self._held = False
        # Sorted by the original arrival and the unique tie-breaker. Only
        # the first live waiter is woken by a release, rather than waking
        # every thread and making each scan the whole queue.
        self._waiting: list[tuple[float, int, threading.Event]] = []
        self._numbers = itertools.count()

    def _wake_head(self):
        if self._waiting and not self._held:
            self._waiting[0][2].set()

    def acquire(self, blocking: bool = True, timeout: float = -1, since: float | None = None) -> bool:
        if not blocking:
            timeout = 0
        with self._changed:
            if not self._held and not self._waiting:
                self._held = True
                return True
            if self._held and timeout == 0:
                return False
            me = (time.perf_counter() if since is None else since, next(self._numbers), threading.Event())
            bisect.insort_right(self._waiting, me)
            deadline = None if timeout < 0 else time.perf_counter() + timeout

        got = False
        try:
            while True:
                with self._changed:
                    if not self._held and self._waiting[0] is me:
                        self._waiting.pop(0)
                        self._held = got = True
                        return True
                    remaining = None if deadline is None else deadline - time.perf_counter()
                    if remaining is not None and remaining <= 0:
                        return False
                    # Clear under the same mutex used to signal; a release
                    # between clear() and wait() cannot be lost.
                    me[2].clear()
                me[2].wait(remaining)
        finally:
            if not got:
                with self._changed:
                    index = bisect.bisect_left(self._waiting, me)
                    self._waiting.pop(index)
                    self._wake_head()

    def release(self) -> None:
        with self._changed:
            if not self._held:
                raise RuntimeError("release of a turn that nobody holds")
            self._held = False
            self._wake_head()

    def locked(self) -> bool:
        return self._held

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()
