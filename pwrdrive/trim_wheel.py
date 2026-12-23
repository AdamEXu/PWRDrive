"""The flightstick's trim wheel (10f5:7055), decoded report by report into detents and presses.

The stick miscounts its own wheel. UP only ever counts the right way but overshoots, up to 28
counts in one report. DOWN counts partly backwards, at flick speed more backwards than forwards,
so neither the sign nor the size of the sum can be trusted. A stroke's direction is therefore
decided by how many of its changes count DOWN, and its size by the changes that fit it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

WHEEL_AXIS = 7
WHEEL_BUTTON = 14
STALE_NS = 100_000_000
STROKE_IDLE_NS = 120_000_000
PRESS_DEBOUNCE_NS = 40_000_000
DOWN_SHARE = 0.3
SURE_UP_CHANGES = 8
COUNTS = 1024
COUNTS_PER_DETENT = 2


class Report(Protocol):
    @property
    def t(self) -> int: ...

    @property
    def axes(self) -> tuple[float, ...]: ...

    @property
    def buttons(self) -> int: ...


def counter(axis: float) -> int:
    # The Dial is bytes 15-16 of the report, little-endian. Its low 6 bits are always 0x3F; the
    # 10 above them are a wrapping counter that UP lowers and DOWN raises, 2 counts a detent.
    return round((axis + 1.0) * 32767.5) >> 6


class Stroke:
    """One roll of the wheel. `given` is what has been reported of it, in detents, DOWN positive."""

    def __init__(self):
        self.changes = self.downs = 0
        self.up_counts = self.down_counts = 0
        self.given = 0

    def add(self, delta: int) -> int:
        """The detents to report now. A DOWN stroke shows as it goes. An UP one waits for its
        end, unless it is long and has not counted DOWN once: a DOWN flick can begin with
        backward counts."""
        self.changes += 1
        if delta > 0:
            self.downs += 1
            self.down_counts += min(delta, COUNTS_PER_DETENT)
        elif delta == -1:
            self.up_counts += 1
        if self.given > 0 or 2 * self.downs >= self.changes:
            return self._give(self._down())
        if self.downs == 0 and self.changes >= SURE_UP_CHANGES:
            return self._give(self._up())
        return 0

    def end(self) -> int:
        """The detents still to report, which takes back a wrong start."""
        down = self.downs >= DOWN_SHARE * self.changes
        return self._give(self._down() if down else self._up())

    def _down(self) -> int:
        return max(1, self.down_counts // COUNTS_PER_DETENT)

    def _up(self) -> int:
        # Only single counts: a slow detent's overshoot arrives as larger ones.
        return -max(1, self.up_counts // COUNTS_PER_DETENT)

    def _give(self, total: int) -> int:
        more, self.given = total - self.given, total
        return more


class TrimDecoder:
    def __init__(
        self, stale_ns: int = STALE_NS, axis: int = WHEEL_AXIS, button: int = WHEEL_BUTTON
    ):
        self.stale_ns, self.axis, self.button = stale_ns, axis, button
        self.before: Report | None = None
        self.stroke: Stroke | None = None
        self.changed = 0
        self.released: int | None = None

    def follow(self, reports: Sequence[Report | None]) -> tuple[list[int | None], int]:
        """Takes every report in order, None where the stick was lost. Returns when the wheel
        went down, with None for each break in the stream (a lost stick or more than `stale_ns`
        without a report), and the detents rolled, DOWN positive. What the wheel did during a
        break is not counted, and a press already held when the stick comes back is not one."""
        presses: list[int | None] = []
        detents = 0
        for s in reports:
            before, self.before = self.before, s
            if s is None or before is None:
                presses.append(None)
                detents += self._end()
                continue
            if s.t - before.t > self.stale_ns:
                presses.append(None)
                detents += self._end()
            else:
                detents += self._roll(before, s)
            if self._pressed(before, s):
                presses.append(s.t)
        return presses, detents

    def _roll(self, before: Report, s: Report) -> int:
        delta = counter(s.axes[self.axis]) - counter(before.axes[self.axis])
        delta = (delta + COUNTS // 2) % COUNTS - COUNTS // 2
        detents = self._end() if s.t - self.changed > STROKE_IDLE_NS else 0
        if delta:
            self.changed = s.t
            self.stroke = self.stroke or Stroke()
            detents += self.stroke.add(delta)
        return detents

    def _end(self) -> int:
        stroke, self.stroke = self.stroke, None
        return stroke.end() if stroke else 0

    def _pressed(self, before: Report, s: Report) -> bool:
        was, down = before.buttons >> self.button & 1, s.buttons >> self.button & 1
        if was and not down:
            self.released = s.t
        bounce = self.released is not None and s.t - self.released < PRESS_DEBOUNCE_NS
        return bool(down and not was and not bounce)
