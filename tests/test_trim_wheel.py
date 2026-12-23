"""The trim wheel's decoder on made-up reports, and through the MuJoCo simulator's source."""

import gzip
from pathlib import Path

import flightstick_rig
import pytest
import stick_rig
from stick_rig import PRESS, WHEEL_BUTTON, dial

from pwrdrive.config.models import RobotParams
from pwrdrive.control import stick as control
from pwrdrive.control.flightstick import FlightstickSource, watch
from pwrdrive.dash_sim import stick as dash
from pwrdrive.trim_wheel import WHEEL_AXIS, TrimDecoder, counter

MS = 1_000_000
STEP = 6
LOG = Path(__file__).parent / "data" / "trim_wheel_capture.log.gz"


class Wheel:
    """Reports `STEP` ms apart from a wheel whose counter the test moves."""

    def __init__(self, count=500):
        self.decoder = TrimDecoder()
        self.t, self.count, self.down = 1000, count, False
        self.presses: list[int | None] = []
        self.say(0)
        self.presses.clear()

    def say(self, delta=0, after=STEP):
        self.t += after
        self.count = (self.count + delta) % 1024
        axes = (0.0,) * WHEEL_AXIS + (dial(self.count),)
        sample = dash.Sample(self.t * MS, axes, PRESS if self.down else 0)
        presses, detents = self.decoder.follow([sample])
        self.presses += presses
        return detents

    def roll(self, *deltas):
        return sum(self.say(d) for d in deltas)

    def rest(self, ms=150):
        return sum(self.say() for _ in range(ms // STEP))

    def press(self, held=60):
        self.down = True
        self.say()
        self.say(after=held)
        self.down = False
        self.say()

    def lose(self):
        presses, detents = self.decoder.follow([None])
        self.presses += presses
        return detents


def test_the_counter_is_the_top_ten_bits_of_the_dial():
    report = bytearray(control.REPORT_LEN)
    report[0] = control.REPORT_ID
    for count in range(1024):
        report[15:17] = (count << 6 | 0x3F).to_bytes(2, "little")
        for module in (control, dash):
            assert counter(module.decode(report, 0).axes[WHEEL_AXIS]) == count


@pytest.mark.parametrize("start", [1019, 1020, 1021, 1022, 1023])
def test_the_counter_wraps(start):
    w = Wheel(start)
    assert w.roll(*[1] * 10) + w.rest() == 5
    assert w.count == (start + 10) % 1024
    assert w.roll(*[-1] * 10) + w.rest() == -5
    assert w.count == start


def test_a_slow_detent_either_way():
    w = Wheel()
    for deltas, detents in [([1, 1], 1), ([2], 1), ([-4, 1, 1], 1), ([-1, -1], -1), ([-2], -1),
                            ([-1, -1, -2, -8], -1)]:  # fmt: skip
        assert w.roll(*deltas) + w.rest() == detents, deltas


def test_the_backward_counts_of_a_fast_down_roll_are_ignored():
    w = Wheel()
    assert w.roll(-3, 2, 5, -8, -7, -2, 1, 1, -28, 1) + w.rest() == 3


def test_down_shows_at_once_and_grows():
    w = Wheel()
    assert [w.say(1) for _ in range(6)] == [1, 0, 0, 1, 0, 1]
    assert w.rest() == 0


def test_up_waits_for_the_stroke_to_end_unless_it_is_long():
    w = Wheel()
    assert w.roll(*[-1] * 7) == 0
    assert [w.say() for _ in range(21)] == [0] * 20 + [-3]
    assert [w.say(-1) for _ in range(12)] == [0] * 7 + [-4, 0, -1, 0, -1]
    assert w.rest() == 0


def test_a_wrong_start_is_taken_back():
    w = Wheel()
    assert w.roll(1, -1, -1, -1, -1, -1, -1) == 1
    assert w.rest() == -4


def test_strokes_are_told_apart_by_120_ms_without_a_change():
    w = Wheel()
    w.roll(1, 1)
    assert w.rest(114) == 0
    assert w.roll(-1, -1) == 0
    assert w.rest() == 0
    w.roll(1, 1)
    w.rest(126)
    assert w.roll(-1, -1) + w.rest() == -1


def test_a_short_silence_mid_roll_keeps_the_roll_and_a_long_one_ends_it():
    w = Wheel()
    assert w.roll(1, 1) == 1
    assert w.say(6, after=100) == 1
    assert w.roll(1, 1) == 1
    assert w.say(300, after=101) == 0
    assert w.rest() == 0
    assert w.presses == [None]
    w = Wheel()
    assert w.roll(-1, -1, -1, -1) == 0
    assert w.say(-300, after=101) == -2
    assert w.rest() == 0


def test_unplugged_mid_roll_and_back():
    w = Wheel()
    assert w.roll(-1, -1, -1, -1) == 0
    assert w.lose() == -2
    assert w.lose() == 0
    assert w.say(250, after=40) == 0
    assert w.rest() == 0
    assert w.roll(1, 1) == 1
    assert w.presses == [None, None, None]


def test_a_press_during_a_roll_counts_and_leaves_the_roll_alone():
    w = Wheel()
    rolled = w.roll(1, 1, 1)
    w.down = True
    pressed_at = (w.t + STEP) * MS
    rolled += w.roll(1, 0, 1, 1)
    w.down = False
    rolled += w.roll(1, 1, 1) + w.rest()
    assert (rolled, w.presses) == (4, [pressed_at])
    rolled = w.roll(-1, -1)
    w.press(held=50)
    rolled += w.roll(-1, -1) + w.rest()
    assert (rolled, len(w.presses)) == (-2, 2)


def test_a_rise_within_40_ms_of_the_last_release_is_a_bounce():
    w = Wheel()
    counted = []
    for gap, held in ((20, 4), (20, 60), (6, 10), (2, 2), (39, 60), (40, 60), (90, 60)):
        w.down = True
        w.say(after=gap)
        counted.append(w.t * MS in w.presses)
        w.down = False
        w.say(after=held)
    assert counted == [True, False, False, False, False, True, True]


class Tape:
    """A reader that has already heard everything."""

    def __init__(self):
        self.samples = []
        for line in gzip.decompress(LOG.read_bytes()).decode().splitlines():
            if line[0].isdigit():
                t, data = line.split()
                self.samples.append(control.decode(bytes.fromhex(data), round(float(t) * MS)))
        self.reports = len(self.samples)
        self.at = 0
        self.now = 0

    def clock(self):
        return self.now

    def take(self):
        start = self.at
        while self.at < len(self.samples) and self.samples[self.at].t <= self.now:
            self.at += 1
        return self.samples[start : self.at]


@pytest.mark.parametrize("period_ms", [5, 20, 1000])
def test_the_mujoco_simulators_source_hears_the_capture_the_same(period_ms):
    tape = Tape()
    want = TrimDecoder().follow(tape.samples)
    start, end = tape.samples[0].t, tape.samples[-1].t + 1001 * MS
    source = FlightstickSource(RobotParams(), tape)
    presses, notches = [], 0
    for now in range(start, end, period_ms * MS):
        tape.now = now
        source.poll()
        presses += source.presses()
        notches += source.notches()
    assert (presses, notches) == want
    assert (source.presses(), source.notches()) == ([], 0)
    assert len(presses) == 4 and presses[0] is None


def test_the_live_view_prints_rolls_and_clean_presses(capsys):
    bus = flightstick_rig.FakeHid()
    down = 1 << WHEEL_BUTTON
    for count, buttons in ((10, 0), (11, 0), (12, 0), (12, down), (12, 0), (12, down)):
        axes = (0.0,) * WHEEL_AXIS + (dial(count),)
        bus.reports.put(stick_rig.report(axes, buttons))
    watch(bus.api(), 0.3)
    out = capsys.readouterr().out
    assert out.count("SCROLLPRESS     PRESSED") == 1 and "released" not in out
    assert "trim wheel DOWN 1, +1 detents in all" in out
