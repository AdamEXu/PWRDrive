import struct

import ntcore
import pytest
from test_dash_stick import FakeStick, StubReader, wait_for

from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.contract import Ack, Drive, Ended, Status, Trip
from pwrdrive.dash_sim.fsd import CENTRED, FsdController, Inputs, Stick
from pwrdrive.dash_sim.server import Options, SimRobot, parse_cycle
from pwrdrive.dash_sim.stick import (
    DOUBLE_PRESS_S,
    REPORT_LEN,
    STANCE_GAIN,
    STANCE_STEP,
    TRIM_AXIS,
    TRIM_PRESS,
    Binding,
    LiveStick,
    Sample,
    StickReader,
    Trim,
    TrimState,
    TrimWheel,
)
from pwrdrive.dash_sim.world import DEFAULT_DRIVER, Mode, SimWorld

needs_driver = pytest.mark.skipif(not DEFAULT_DRIVER.exists(), reason="driver.npz is missing")
COUNT = 2.0 / 65535.0
PRESS = 1 << TRIM_PRESS


def test_the_defaults_are_the_robots_trim_wheel():
    w = TrimWheel()
    assert (TRIM_PRESS, TRIM_AXIS, DOUBLE_PRESS_S, STANCE_STEP) == (14, 7, 0.35, 5)
    assert (w.button, w.axis, w.double_press_s, w.gain, w.step) == (14, 7, 0.35, STANCE_GAIN, 5)
    for bad in ({"double_press_s": 0.0}, {"step": 0}, {"step": 201}, {"axis": 8},
                {"button": 32}):  # fmt: skip
        with pytest.raises(ValueError):
            TrimWheel(**bad)


def presses(state, times, active=False):
    return [state.step([t], None, active) for t in times]


def test_a_double_press_engages_and_a_single_press_does_nothing():
    s = TrimState(TrimWheel())
    assert s.step([10.0], None, False) == Trim()
    assert s.step([], None, False) == Trim()
    assert s.step([10.3], None, False) == Trim(engage=True)
    s = TrimState(TrimWheel())
    assert presses(s, [10.0, 11.0, 12.0, 12.5]) == [Trim()] * 4
    s = TrimState(TrimWheel())
    assert s.step([10.0, 10.1], None, False) == Trim(engage=True)


def test_the_window_is_from_press_to_press_and_inclusive():
    s = TrimState(TrimWheel())
    assert presses(s, [10.0, 10.35]) == [Trim(), Trim(engage=True)]
    s = TrimState(TrimWheel())
    assert presses(s, [10.0, 10.351, 10.70]) == [Trim(), Trim(), Trim(engage=True)]
    s = TrimState(TrimWheel(double_press_s=0.5))
    assert presses(s, [10.0, 10.5]) == [Trim(), Trim(engage=True)]


def test_a_single_press_while_active_cancels_at_once():
    s = TrimState(TrimWheel())
    assert s.step([10.0], None, True) == Trim(cancel=True)
    assert s.step([11.0], None, True) == Trim(cancel=True)


def test_no_cancel_then_engage_and_no_engage_then_cancel():
    s = TrimState(TrimWheel())
    assert s.step([10.0], None, True) == Trim(cancel=True)
    assert s.step([10.2], None, False) == Trim()
    assert s.step([10.5], None, False) == Trim()
    assert s.step([10.8], None, False) == Trim()
    assert s.step([11.2], None, False) == Trim()
    assert s.step([11.4], None, False) == Trim(engage=True)
    assert s.step([11.6], None, True) == Trim()
    assert s.step([11.9], None, True) == Trim()
    assert s.step([12.3], None, True) == Trim(cancel=True)
    s = TrimState(TrimWheel())
    assert s.step([10.0, 10.1, 10.2], None, False) == Trim(engage=True)
    assert s.step([10.0 + 0.1 * 3], None, True) == Trim()


def wheel(state, positions, active=False):
    return [state.step([], a, active).stance for a in positions]


def test_rolling_the_wheel_steps_the_stance_and_carries_the_rest():
    s = TrimState(TrimWheel(gain=1000.0, step=5))
    assert wheel(s, [0.0, 0.004, 0.008, 0.012]) == [0, 0, 5, 5]
    assert s.carry == pytest.approx(2.0)
    assert wheel(s, [0.002]) == [-5]
    assert wheel(s, [0.002 - 0.05]) == [-50]
    s = TrimState(TrimWheel(gain=-1000.0, step=5))
    assert wheel(s, [0.0, 0.01]) == [0, -10]


def test_the_seam_is_crossed_the_short_way():
    s = TrimState(TrimWheel(gain=1000.0, step=5))
    assert wheel(s, [0.99, -0.99]) == [0, 20]
    assert wheel(s, [0.99]) == [-20]
    assert wheel(s, [1.0, -1.0, -0.995]) == [10, 0, 5]


def test_jitter_does_not_creep():
    s = TrimState(TrimWheel(gain=1000.0, step=5))
    base = 0.25
    jitter = [base + (COUNT if k % 2 else 0.0) for k in range(1000)]
    assert sum(wheel(s, jitter)) == 0
    s = TrimState(TrimWheel(gain=1e6, step=5))
    assert sum(wheel(s, [base + k * COUNT for k in range(100)])) == 0
    assert sum(wheel(s, [base + 2 * k * COUNT for k in range(100)])) > 0


def test_a_gap_in_the_samples_moves_nothing():
    s = TrimState(TrimWheel(gain=1000.0, step=5))
    assert wheel(s, [0.0, None, 0.5, 0.51]) == [0, 0, 0, 10]


def report(axes=(0.0,) * 8, buttons=0):
    r = bytearray(REPORT_LEN)
    r[0] = 0x01
    struct.pack_into("<8H", r, 1, *(round((a + 1.0) / 2.0 * 65535) for a in axes))
    r[18:22] = buttons.to_bytes(4, "little")
    return list(r)


def test_the_reader_counts_every_press_from_every_report():
    fake = FakeStick()
    fake.reports.put(report(buttons=PRESS))
    reader = StickReader(fake, report=lambda _: None, silent_s=60.0).start()
    try:
        for b in (PRESS, 0, PRESS, 0, 0, PRESS, PRESS, 1 << 4, 1 << 13):
            fake.reports.put(report(buttons=b))
        assert wait_for(lambda: reader.reports == 10)
        got = reader.presses()
        assert len(got) == 2 and got == sorted(got)
        assert reader.presses() == []
    finally:
        reader.close()
    assert fake.writes == []


def test_a_press_held_through_unplugging_is_not_a_new_press():
    fake = FakeStick()
    reader = StickReader(fake, report=lambda _: None, reopen_s=0.01, silent_s=60.0).start()
    try:
        fake.reports.put(report())
        fake.reports.put(report(buttons=PRESS))
        assert wait_for(lambda: reader.reports == 2)
        assert len(reader.presses()) == 1
        fake.plugged = False
        assert wait_for(lambda: not reader.connected)
        fake.plugged = True
        assert wait_for(lambda: reader.connected)
        fake.reports.put(report(buttons=PRESS))
        fake.reports.put(report(buttons=PRESS))
        assert wait_for(lambda: reader.reports == 4)
        assert reader.presses() == []
    finally:
        reader.close()


class Planner:
    def __init__(self):
        self.refuse = ""
        self.checks = []

    def adjust(self, x, y):
        return x, y

    def route_ok(self, target):
        return True

    def covered(self, target):
        return False

    def engage_check(self, target, trip):
        self.checks.append((target, trip))
        return self.refuse


class Bench:
    def __init__(self, base=Drive.HUMAN):
        self.planner = Planner()
        self.ctl = FsdController(self.planner)
        self.base = base
        self.loops = 0
        self.steps = []

    def loop(self, stick=CENTRED, engage=False, cancel=False, stance=0, inputs_ok=True):
        inp = Inputs(round(self.loops * c.LOOP_S, 6), self.base, stick, inputs_ok=inputs_ok,
                     planner_cycle=self.loops % 5 == 0, engage_checked=engage,
                     cancel_pressed=cancel, stance_nudge=stance)  # fmt: skip
        step = self.ctl.step(inp)
        self.loops += 1
        self.steps.append(step)
        return step

    def run(self, n):
        return [self.loop() for _ in range(n)]


def test_the_checked_engage_waits_for_a_plan_and_engages_own_play():
    b = Bench()
    b.run(1)
    step = b.loop(engage=True)
    assert not b.ctl.engaged and b.ctl.pending is not None and step.refused is None
    steps = b.run(4)
    assert b.ctl.engaged and [s.engaged for s in steps] == [False, False, False, True]
    assert b.planner.checks == [(None, Trip.NONE)]
    assert b.ctl.value() == c.FsdValue(Status.DRIVING, Trip.NONE)
    assert all(s.acks == [] and s.refused is None for s in b.steps)


def test_a_refused_engage_changes_nothing_and_says_why_without_an_ack():
    b = Bench()
    b.planner.refuse = "safety STOPPED in 1.5 s"
    b.run(1)
    before = b.ctl.value()
    b.loop(engage=True)
    steps = b.run(4)
    assert not b.ctl.engaged and b.ctl.drive == Drive.HUMAN and b.ctl.value() == before
    assert [s.refused for s in steps if s.refused] == [
        (Ack.ENGAGE_REFUSED, "safety STOPPED in 1.5 s")]  # fmt: skip
    assert all(s.acks == [] for s in b.steps)


def test_the_checked_engage_is_not_allowed_while_driving_or_off_human():
    b = Bench()
    step = b.loop(stick=Stick(0.2, 0.0, 0.0), engage=True)
    assert step.refused == (Ack.NOT_ALLOWED, "the driver is driving") and b.ctl.pending is None
    step = b.loop(engage=True, inputs_ok=False)
    assert step.refused == (Ack.NOT_ALLOWED, "FSD's inputs are missing")
    b = Bench(Drive.PARKED)
    assert b.loop(engage=True).refused == (Ack.NOT_ALLOWED, "not HUMAN")
    b = Bench()
    b.run(1)
    b.loop(engage=True)
    step = b.loop(stick=Stick(0.0, 0.2, 0.0))
    assert step.refused == (Ack.NOT_ALLOWED, "the driver is driving") and not b.ctl.engaged
    b.loop(engage=True)
    assert b.loop(cancel=True).refused == (Ack.NOT_ALLOWED, "the driver is driving")
    b.run(10)
    assert not b.ctl.engaged and b.planner.checks == []


def test_a_cancel_is_a_driver_takeover_without_the_latch():
    b = Bench()
    b.loop(engage=True)
    b.run(5)
    assert b.ctl.engaged
    step = b.loop(stick=Stick(0.12, 0.0, 0.0), cancel=True)
    assert step.ended == Ended.DRIVER_TAKEOVER and step.takeover
    assert b.ctl.drive == Drive.HUMAN and b.ctl.mask == (True, True, True)
    assert b.ctl.value() == c.FsdValue(ended=Ended.DRIVER_TAKEOVER)
    assert b.loop(cancel=True).ended is None


def test_the_stance_moves_at_any_time_clamped_and_engaging_keeps_it():
    b = Bench()
    assert b.ctl.offense == 0
    for _ in range(25):
        b.loop(stance=5)
    assert b.ctl.offense == 100 and b.ctl.value().offense == 100
    b.loop(stance=-30)
    assert b.ctl.offense == 70
    b.loop(engage=True)
    b.run(4)
    assert b.ctl.engaged and b.ctl.value() == c.FsdValue(Status.DRIVING, Trip.NONE, 70)
    for _ in range(40):
        b.loop(stance=-5)
    assert b.ctl.value().offense == -100
    b.loop(cancel=True)
    assert b.ctl.value() == c.FsdValue(offense=-100, ended=Ended.DRIVER_TAKEOVER)
    b.base = Drive.PARKED
    b.loop(stance=10)
    assert b.ctl.offense == 0
    b.loop(stance=10)
    assert b.ctl.offense == 10
    for base in (Drive.TEST, Drive.FAULT, Drive.ESTOP):
        b.base = base
        b.loop(stance=10)
        assert b.ctl.offense == 10


class Robot:
    def __init__(self, planner=None):
        self.reader, self.now = StubReader(), [100.0]
        live = LiveStick(self.reader, Binding(), clock=lambda: self.now[0])
        self.world = SimWorld("2026", seed=3)
        self.inst = ntcore.NetworkTableInstance.create()
        self.said = []
        self.robot = SimRobot(self.world, Options(cycle=parse_cycle("HUMAN:600")), self.inst,
                              stick=live, on_stick=lambda t, s: self.said.append(s))  # fmt: skip
        if planner is not None:
            self.robot.fsd.planner = planner
        self.fsd = self.inst.getRawTopic(c.FSD).subscribe(
            c.TOPICS[c.FSD].type_string, b"", ntcore.PubSubOptions(sendAll=True, pollStorage=500)
        )
        self.axis = 0.0

    def loop(self, n=1, press=False, roll=0.0, **axes):
        for k in range(n):
            self.now[0] += c.LOOP_S
            self.axis = (self.axis + roll + 1.0) % 2.0 - 1.0
            extra = [0.0] * 5
            extra[TRIM_AXIS - 3] = self.axis
            if press and k == 0:
                self.reader.pressed.append(self.now[0])
            self.reader.s = Sample(self.now[0], (axes.get("x", 0.0), axes.get("y", 0.0),
                                   axes.get("z", 0.0), *extra), 0)  # fmt: skip
            self.robot.loop()

    def values(self):
        return [c.unpack_fsd(v.value) for v in self.fsd.readQueue()]

    def close(self):
        self.fsd.close()
        self.robot.close()
        ntcore.NetworkTableInstance.destroy(self.inst)


@needs_driver
def test_the_trim_wheel_drives_fsd_on_the_sim_robot():
    planner = Planner()
    r = Robot(planner)
    try:
        r.loop(10)
        assert r.robot.drive == Drive.HUMAN
        r.loop(1, roll=0.02)
        assert r.robot.fsd.offense == 20
        assert r.values()[-1].offense == 20
        r.loop(4, roll=-0.0026)
        assert r.robot.fsd.offense == 10
        r.loop(1, press=True)
        r.loop(30)
        assert not r.robot.fsd.engaged and r.said == []
        r.loop(1, press=True)
        r.loop(10)
        r.loop(1, press=True)
        r.loop(10)
        assert r.robot.fsd.engaged and r.world.mode == Mode.FSD and r.robot.drive == Drive.FSD
        assert r.robot.fsd.value() == c.FsdValue(Status.DRIVING, Trip.NONE, 10)
        assert r.said == ["double press: engage own play"]
        r.loop(1, roll=0.0508)
        assert r.robot.fsd.value().offense == 60 and r.robot.fsd.engaged
        r.loop(1, press=True)
        assert r.robot.fsd.engaged and len(r.said) == 1
        r.loop(20)
        r.loop(1, press=True)
        assert not r.robot.fsd.engaged and r.robot.fsd.ended == Ended.DRIVER_TAKEOVER
        assert r.robot.drive == Drive.HUMAN and r.world.mode == Mode.HUMAN
        r.loop(5)
        r.loop(1, press=True)
        r.loop(30)
        assert not r.robot.fsd.engaged
        assert r.said[1:] == ["press: cancel"]

        planner.refuse = "contact kind 1 in 0.40 s"
        r.loop(1, press=True)
        r.loop(5)
        r.loop(1, press=True)
        r.loop(10)
        assert not r.robot.fsd.engaged and r.robot.drive == Drive.HUMAN
        assert r.said[2:] == [
            "double press: engage own play",
            "engage refused, ack 6 if it had one: contact kind 1 in 0.40 s",
        ]
        planner.refuse = ""
        r.loop(30)
        r.loop(1, press=True)
        r.loop(5)
        r.loop(1, press=True)
        r.loop(10)
        assert r.robot.fsd.engaged
        r.loop(1, y=-0.6)
        assert not r.robot.fsd.engaged and r.robot.fsd.ended == Ended.DRIVER_TAKEOVER
        assert [v.status for v in r.values()].count(Status.DRIVING) >= 1
    finally:
        r.close()


@needs_driver
def test_the_real_engage_check_engages_own_play_or_refuses_with_a_reason():
    r = Robot()
    try:
        r.loop(20)
        r.loop(1, press=True)
        r.loop(5)
        r.loop(1, press=True)
        r.loop(15)
        assert r.said[0] == "double press: engage own play"
        if r.robot.fsd.engaged:
            assert r.robot.fsd.trip == Trip.NONE and r.world.mode == Mode.FSD and len(r.said) == 1
        else:
            assert len(r.said) == 2 and r.said[1].startswith("engage refused, ack 6")
    finally:
        r.close()
