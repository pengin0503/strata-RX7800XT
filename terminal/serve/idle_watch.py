# SPDX-FileCopyrightText: 2026 MistVVK and the Strata / XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""terminal/serve/idle_watch.py - shared per-process idle scheduler and deep-sleep guard."""
from __future__ import annotations

import heapq
import itertools
import threading
import time
from collections.abc import Callable

FAIL_LIMIT = 3  # rounds in a row a repeating action may fail before the watch drops it


class Watch:
    """Single-thread heap scheduler that dispatches one-shot and recurring idle actions."""

    def __init__(self) -> None:
        self.cv = threading.Condition()
        self.items: list[tuple[float, int, float, Callable[[], bool | None], int]] = []
        self.serial = itertools.count()
        self.thread: threading.Thread | None = None

    def add(
        self,
        delay: float,
        action: Callable[[], bool | None],
        repeat: bool = False,
        fails: int = 0,
    ) -> None:
        """Run ``action`` after ``delay`` seconds, optionally repeating after it finishes.

        Actions execute on their own daemon threads so they never block each other.
        """
        with self.cv:
            heapq.heappush(
                self.items,
                (time.monotonic() + delay, next(self.serial), delay if repeat else 0.0, action, fails),
            )
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, daemon=True, name="strata-idle-watch")
                self.thread.start()
            self.cv.notify()

    def _run(self) -> None:
        while True:
            with self.cv:
                while not self.items:
                    self.cv.wait()
                due, _, interval, action, fails = self.items[0]
                wait = due - time.monotonic()
                if wait > 0:
                    self.cv.wait(wait)
                    continue
                heapq.heappop(self.items)
            threading.Thread(target=self._call, args=(interval, action, fails), daemon=True).start()

    def _call(self, interval: float, action: Callable[[], bool | None], fails: int = 0) -> None:
        """Execute ``action`` on its own thread, dropping repeating actions after FAIL_LIMIT consecutive errors."""
        again: bool | None = None
        try:
            again = action()
        except Exception as e:
            print(
                f"[strata] WARNING: idle action {getattr(action, '__qualname__', None) or repr(action)} "
                f"failed ({e!r})",
                flush=True,
            )
            fails += 1
        else:
            fails = 0  # FAIL_LIMIT is consecutive failures, not lifetime failures
        if interval and again is not False and fails < FAIL_LIMIT:
            self.add(interval, action, repeat=True, fails=fails)


class DeepSleepGuard:
    """Inactivity guard that triggers deep-sleep release once idle for ``idle_timeout_s``."""

    def __init__(
        self,
        idle_timeout_s: float,
        on_enter_sleep: Callable[[], None],
        on_wake: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if idle_timeout_s <= 0:
            raise ValueError("idle_timeout_s must be positive")
        self.idle_timeout_s = float(idle_timeout_s)
        self._on_enter_sleep = on_enter_sleep
        self._on_wake = on_wake
        self._clock = clock
        self._lock = threading.Lock()
        self._last_activity = self._clock()
        self._sleeping = False
        self._stopped = False
        self._armed = False

    @property
    def sleeping(self) -> bool:
        with self._lock:
            return self._sleeping

    def touch(self) -> bool:
        """Record activity; returns True if the guard transitioned out of deep sleep."""
        woke = False
        with self._lock:
            self._last_activity = self._clock()
            if self._sleeping:
                self._sleeping = False
                woke = True
        if woke and self._on_wake is not None:
            self._on_wake()
        return woke

    def poll(self) -> bool:
        """Check whether the idle timeout has elapsed. Returns False once stopped."""
        enter = False
        with self._lock:
            if self._stopped:
                return False
            if not self._sleeping and (self._clock() - self._last_activity) >= self.idle_timeout_s:
                self._sleeping = True
                enter = True
        if enter:
            try:
                self._on_enter_sleep()
            except Exception:
                with self._lock:
                    self._sleeping = False
                raise
        return True

    def arm(self, scheduler: Watch, check_interval_s: float | None = None) -> None:
        """Register periodic deep-sleep polling on ``scheduler``."""
        interval = check_interval_s if check_interval_s is not None else min(1.0, self.idle_timeout_s / 2.0)
        if interval <= 0:
            raise ValueError("check_interval_s must be positive")
        with self._lock:
            if self._armed or self._stopped:
                return
            self._armed = True
        scheduler.add(interval, self.poll, repeat=True)

    def stop(self) -> None:
        """Stop future polling callbacks."""
        with self._lock:
            self._stopped = True


watch = Watch()
