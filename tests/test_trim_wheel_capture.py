"""The owner's own rolls and presses, replayed through the live path.

`tests/data/trim_wheel_capture.log.gz` is a guided capture of the stick's raw reports, whole. Each
STEP line marks when a prompt's time began. The next prompt was already on screen for the last 2 s
before its STEP line, so a roll that starts there, after time to react, follows that next prompt.
"""

import gzip
import threading
from pathlib import Path

import pytest

from pwrdrive.dash_sim import stick as dash
from pwrdrive.dash_sim.stick import Binding, LiveStick, StickReader

LOG = Path(__file__).parent / "data" / "trim_wheel_capture.log.gz"
MS = 1_000_000
LOOP = 20 * MS
LEAD_IN = 2000 * MS
REACTION = 250 * MS
APART = 130 * MS
UP, DOWN = -1, 1
SLOW_UP, SLOW_DOWN, FLICK_UP, FLICK_DOWN, SPIN_UP, SPIN_DOWN, SINGLE, DOUBLE = range(1, 9)
ASKED = {SLOW_UP: UP, SLOW_DOWN: DOWN, FLICK_UP: UP, FLICK_DOWN: DOWN, SPIN_UP: UP,
         SPIN_DOWN: DOWN}  # fmt: skip


def load():
    steps, reports = [], []
    for line in gzip.decompress(LOG.read_bytes()).decode().splitlines():
        if line.startswith("STEP"):
            steps.append(round(float(line.rpartition("t=")[2]) * MS))
        elif not line.startswith("#"):
            t, data = line.split()
            reports.append((round(float(t) * MS), list(bytes.fromhex(data))))
    return steps, reports


STEPS, REPORTS = load()


def prompt(t):
    step = sum(start <= t for start in STEPS) - 1
    return step + (step + 1 < len(STEPS) and t > STEPS[step + 1] - LEAD_IN + REACTION)


def strokes():
    """(prompt, first change, last change) of every roll, from the dial's bytes alone."""
    out, before = [], REPORTS[0][1][15:17]
    for t, data in REPORTS:
        if data[15:17] != before:
            if not out or t - out[-1][2] > APART:
                out.append([prompt(t), t, t])
            out[-1][2] = t
            before = data[15:17]
    return out


STROKES = strokes()


class Tape:
    """The stick and the clock: hands the reader thread every report up to `until`."""

    def __init__(self):
        self.now = REPORTS[0][0]
        self.until = self.at = 0
        self.more = threading.Event()

    def find(self):
        return "tape"

    def open(self, found):
        return self

    def read(self, timeout_ms):
        if self.at == len(REPORTS) or REPORTS[self.at][0] > self.until:
            self.more.wait(timeout_ms / 1000)
            self.more.clear()
            return []
        self.now, data = REPORTS[self.at]
        self.at += 1
        return data

    def close(self):
        pass


@pytest.fixture(scope="module")
def loops():
    """(time, stance points, presses, engaged) of each 20 ms loop."""
    tape = Tape()
    heard = threading.Condition()

    class Reader(StickReader):
        def _heard(self, *args):
            super()._heard(*args)
            with heard:
                heard.notify()

    reader = Reader(tape, clock=lambda: tape.now, report=lambda _: None, silent_s=1e6).start()
    live = LiveStick(reader, Binding(), clock=lambda: tape.now)
    out, due = [], 0
    try:
        for t in range(REPORTS[0][0], REPORTS[-1][0] + LOOP, LOOP):
            while due < len(REPORTS) and REPORTS[due][0] <= t:
                due += 1
            tape.until = t
            tape.more.set()
            with heard:
                assert heard.wait_for(lambda due=due: reader.reports == due, timeout=5)
            tape.now = t
            live()
            trim = live.trim(None)
            presses = [p for p in live.heard[0] if p is not None]
            out.append((t, trim.stance, presses, trim.engage))
    finally:
        reader.close()
    return out


@pytest.fixture(scope="module")
def stance(loops):
    """For each stroke, the (time, points) of the loops that moved the stance."""
    ends = [first for _, first, _ in STROKES[1:]] + [loops[-1][0] + 1]
    return [
        [(t, points) for t, points, *_ in loops if first <= t < end and points]
        for (_, first, _), end in zip(STROKES, ends, strict=True)
    ]


def total(moves):
    return sum(points for _, points in moves)


def of(step, stance):
    return [total(m) for (s, *_), m in zip(STROKES, stance, strict=True) if s == step]


def held(loops, step):
    """The stance after a step that began at 0, clamped as FSD clamps it."""
    out = 0
    for t, points, *_ in loops:
        if prompt(t) == step:
            out = max(-100, min(100, out + points))
    return out


def test_the_capture_is_the_one_measured():
    assert len(REPORTS) == 12439
    assert [sum(s == step for s, *_ in STROKES) for step in ASKED] == [5, 5, 1, 2, 19, 22]


def test_every_stroke_moves_the_stance_the_way_it_was_rolled(stance):
    wrong = [
        (step, (first - STEPS[0]) // MS, total(moves))
        for (step, first, _), moves in zip(STROKES, stance, strict=True)
        if total(moves) * ASKED[step] <= 0
    ]
    assert not wrong, f"{len(wrong)} of {len(STROKES)} wrong: {wrong}"


def test_the_stance_never_starts_the_wrong_way(stance):
    for (step, *_), moves in zip(STROKES, stance, strict=True):
        assert all(points * ASKED[step] > 0 for _, points in moves), (step, moves)


def test_a_slow_notch_is_one_detent(stance):
    assert of(SLOW_UP, stance) == [-dash.STANCE_STEP] * 5
    assert of(SLOW_DOWN, stance) == [dash.STANCE_STEP] * 5


def test_a_flick_of_about_five_notches_is_about_five_detents(stance):
    assert of(FLICK_UP, stance) == [-5 * dash.STANCE_STEP]
    assert of(FLICK_DOWN, stance) == [5 * dash.STANCE_STEP, 9 * dash.STANCE_STEP]


def test_no_stroke_saturates_the_stance(stance, loops):
    assert max(abs(total(m)) for m in stance) <= 50
    assert [held(loops, step) for step in (SLOW_UP, SLOW_DOWN, FLICK_UP)] == [-25, 25, -25]
    assert held(loops, FLICK_DOWN) == 70


def test_one_press_is_one_press_and_a_double_press_is_one_double(loops):
    presses = [t for _, _, pressed, _ in loops for t in pressed]
    assert [prompt(t) for t in presses] == [SINGLE, DOUBLE, DOUBLE]
    assert [prompt(t) for t, *_, engaged in loops if engaged] == [DOUBLE]


def test_down_shows_at_once_and_up_when_the_stroke_is_over(stance):
    for (step, first, last), moves in zip(STROKES, stance, strict=True):
        shown = moves[0][0]
        if ASKED[step] == DOWN:
            assert shown - first < 70 * MS
        else:
            assert shown - last < 150 * MS
        assert moves[-1][0] - last < 150 * MS
