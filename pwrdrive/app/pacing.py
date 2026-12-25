"""When the window's next tick starts, so that simulated time follows the wall clock."""

from __future__ import annotations

import time
from collections.abc import Callable

MAX_BEHIND_S = 0.1
MAX_SPEED_UP = 1.25


class Pacer:
    """Ticks are due on a fixed grid, so a late one does not delay those after it. Time lost to
    slow ticks is made up at no more than ``MAX_SPEED_UP``, and beyond ``MAX_BEHIND_S`` it is
    given up: a machine that cannot keep up runs slow and never hurries by more than that."""

    def __init__(
        self,
        now: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._now, self._sleep = now, sleep
        self._due = self._started = now()

    def tick(self, hz: float) -> None:
        """Waits until the next tick should start. Call once after each."""
        period = 1.0 / hz
        self._due += period
        start = max(self._due, self._started + period / MAX_SPEED_UP)
        while (left := start - self._now()) > 0:
            # macOS ends a sleep late by a share of its length, so the last one is a short one.
            self._sleep(left / 2 if left > 0.001 else left)
        self._started = self._now()
        self._due = max(self._due, self._started - MAX_BEHIND_S)
