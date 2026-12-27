import pytest
from stick_rig import MS, PRESS, SETTLE, FakeStick, Planner, Rig, report, wait_for

from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.contract import Ack, Drive, Ended, Source, Status, Trip
from pwrdrive.dash_sim.fsd import CENTRED, FsdController, Inputs, Stick
from pwrdrive.dash_sim.stick import (
    DOUBLE_PRESS_S,
    STANCE_STEP,
    WHEEL_AXIS,
    WHEEL_BUTTON,
    StickReader,
    Trim,
    TrimState,
    TrimWheel,
)
from pwrdrive.dash_sim.world import DEFAULT_DRIVER, Mode

needs_driver = pytest.mark.skipif(not DEFAULT_DRIVER.exists(), reason="driver.npz is missing")
OWN = Source.OWN_CONTROL


def test_the_defaults_are_the_robots_trim_wheel():
    w = TrimWheel()
    assert (WHEEL_BUTTON, WHEEL_AXIS, DOUBLE_PRESS_S, STANCE_STEP) == (14, 7, 0.45, 5)
    assert (w.button, w.axis, w.double_press_s, w.step) == (14, 7, 0.45, 5)
    for bad in ({"double_press_s": 0.0}, {"step": 0}, {"step": 201}, {"step": -201}, {"axis": 8},
                {"button": 32}):  # fmt: skip
        with pytest.raises(ValueError):
            TrimWheel(**bad)


def times(state, at, started_by=None):
    return [state.step([round(t * 1000) * MS], 0, started_by) for t in at]


def test_a_double_press_engages_and_a_single_press_does_nothing():
    s = TrimState(TrimWheel())
    assert times(s, [10.0]) == [Trim()]
    assert s.step([], 0, None) == Trim()
    assert times(s, [10.3]) == [Trim(engage=True)]
    s = TrimState(TrimWheel())
    assert times(s, [10.0, 11.0, 12.0, 12.5]) == [Trim()] * 4
    s = TrimState(TrimWheel())
    assert s.step([10_000 * MS, 10_100 * MS], 0, None) == Trim(engage=True)


def test_the_window_is_from_press_to_press_and_inclusive():
    s = TrimState(TrimWheel())
    assert s.step([0, 450 * MS], 0, None) == Trim(engage=True)
    s = TrimState(TrimWheel())
    assert s.step([0, 450 * MS + 1], 0, None) == Trim()
    s = TrimState(TrimWheel())
    assert times(s, [10.0, 10.451, 10.90]) == [Trim(), Trim(), Trim(engage=True)]
    s = TrimState(TrimWheel(double_press_s=0.5))
    assert times(s, [10.0, 10.5]) == [Trim(), Trim(engage=True)]


@pytest.mark.parametrize("started_by", Source)
def test_a_single_press_while_active_cancels_at_once(started_by):
    s = TrimState(TrimWheel())
    assert times(s, [10.0, 11.0], started_by) == [Trim(cancel=True)] * 2


def test_no_cancel_then_engage_and_no_engage_then_cancel():
    s = TrimState(TrimWheel())
    assert times(s, [10.0], OWN) == [Trim(cancel=True)]
    assert times(s, [10.2, 10.5, 10.8, 11.3]) == [Trim()] * 4
    assert times(s, [11.5]) == [Trim(engage=True)]
    assert times(s, [11.7, 12.0], OWN) == [Trim()] * 2
    assert times(s, [12.5], OWN) == [Trim(cancel=True)]
    s = TrimState(TrimWheel())
    assert s.step([10_000 * MS, 10_100 * MS, 10_200 * MS], 0, None) == Trim(engage=True)
    assert times(s, [10.3], OWN) == [Trim()]


def test_a_press_cancels_what_the_dashboard_started_wherever_it_falls_in_a_burst():
    s = TrimState(TrimWheel())
    assert times(s, [10.0]) == [Trim()]
    assert times(s, [10.2], Source.CMD) == [Trim(cancel=True)]
    assert times(s, [10.4]) == [Trim()]
    assert times(s, [10.6], Source.CMD) == [Trim(cancel=True)]
    s = TrimState(TrimWheel())
    assert times(s, [10.0, 10.2]) == [Trim(), Trim(engage=True)]
    assert times(s, [10.4], Source.CMD) == [Trim(cancel=True)]


def test_a_break_in_the_stream_ends_a_burst_that_has_not_cancelled():
    a, b = 10_000 * MS, 10_200 * MS
    for loops in ([[a, None, b]], [[a], [None, b]], [[a, None], [b]], [[a, b, None]]):
        s = TrimState(TrimWheel())
        assert [s.step(p, 0, None) for p in loops] == [Trim()] * len(loops), loops
    s = TrimState(TrimWheel())
    assert s.step([a], 0, OWN) == Trim(cancel=True)
    assert s.step([None, a + 150 * MS, a + 300 * MS], 0, None) == Trim()


def test_a_press_too_old_to_engage_still_cancels():
    a, b = 10_000 * MS, 10_200 * MS
    assert TrimState(TrimWheel()).step([a, b], 0, None, engage_from=b) == Trim(engage=True)
    assert TrimState(TrimWheel()).step([a, b], 0, None, engage_from=b + 1) == Trim()
    assert TrimState(TrimWheel()).step([a], 0, OWN, engage_from=b) == Trim(cancel=True)


def test_every_press_of_every_report_counts():
    fake, now = FakeStick(), [0]
    reader = StickReader(fake, clock=lambda: now[0], report=lambda _: None, silent_s=60.0).start()
    try:
        for n, b in enumerate((PRESS, PRESS, 0, PRESS, 0, 0, PRESS, PRESS, 1 << 4, 1 << 13), 1):
            now[0] += 50 * MS
            fake.reports.put(report(buttons=b))
            assert wait_for(lambda n=n: reader.reports == n)
        samples = reader.take()
        assert len(samples) == 10 and reader.take() == []
        pressed, _ = TrimState(TrimWheel()).follow(samples)
        assert pressed == [None, samples[3].t, samples[6].t]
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
        fake.plugged = False
        assert wait_for(lambda: not reader.connected)
        fake.plugged = True
        assert wait_for(lambda: reader.connected)
        fake.reports.put(report(buttons=PRESS))
        fake.reports.put(report(buttons=PRESS))
        assert wait_for(lambda: reader.reports == 4)
        samples = reader.take()
        assert samples[2] is None
        assert TrimState(TrimWheel()).follow(samples)[0] == [None, samples[1].t, None, None]
    finally:
        reader.close()


class Bench:
    refuses = True

    def __init__(self, base=Drive.HUMAN):
        self.planner = Planner()
        self.ctl = FsdController(self.planner, check_driver=self.refuses, refuses=self.refuses)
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


@pytest.fixture(params=[True, False], ids=["refuses", "as shipped"], autouse=True)
def refuses(request, monkeypatch):
    monkeypatch.setattr(Bench, "refuses", request.param)
    return request.param


refusing = pytest.mark.parametrize("refuses", [True], indirect=True)


@refusing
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


@refusing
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


@refusing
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


@needs_driver
def test_the_trim_wheel_drives_fsd_on_the_sim_robot():
    planner = Planner()
    with Rig(planner) as r:
        r.loop(10)
        assert r.robot.drive == Drive.HUMAN
        r.loop(roll=4)
        assert r.robot.fsd.offense == 20
        assert r.values()[-1].offense == 20
        r.loop(SETTLE)
        r.loop(roll=-2)
        r.loop(SETTLE)
        assert r.robot.fsd.offense == 10
        r.loop(press=True)
        r.loop(30)
        assert not r.robot.fsd.engaged and r.said == []
        r.loop(press=True)
        r.loop(10)
        r.loop(press=True)
        r.loop(10)
        assert r.robot.fsd.engaged and r.world.mode == Mode.FSD and r.robot.drive == Drive.FSD
        assert r.robot.fsd.value() == c.FsdValue(Status.DRIVING, Trip.NONE, 10)
        assert r.said == ["double press: engage own play"]
        r.loop(roll=10)
        assert r.robot.fsd.value().offense == 60 and r.robot.fsd.engaged
        r.loop(press=True)
        assert r.robot.fsd.engaged and len(r.said) == 1
        r.loop(20)
        r.loop(press=True)
        assert not r.robot.fsd.engaged and r.robot.fsd.ended == Ended.DRIVER_TAKEOVER
        assert r.robot.drive == Drive.HUMAN and r.world.mode == Mode.HUMAN
        r.loop(5)
        r.loop(press=True)
        r.loop(30)
        assert not r.robot.fsd.engaged
        assert r.said[1:] == ["press: cancel"]

        planner.refuse = "contact kind 1 in 0.40 s"
        r.loop(press=True)
        r.loop(5)
        r.loop(press=True)
        r.loop(10)
        assert not r.robot.fsd.engaged and r.robot.drive == Drive.HUMAN
        assert r.said[2:] == [
            "double press: engage own play",
            "engage refused, ack 6 if it had one: contact kind 1 in 0.40 s",
        ]
        planner.refuse = ""
        r.loop(30)
        r.engage()
        r.loop(y=-0.6)
        assert not r.robot.fsd.engaged and r.robot.fsd.ended == Ended.DRIVER_TAKEOVER
        assert [v.status for v in r.values()].count(Status.DRIVING) >= 1


@needs_driver
def test_the_real_engage_check_engages_own_play_or_refuses_with_a_reason():
    with Rig() as r:
        r.loop(20)
        r.loop(press=True)
        r.loop(5)
        r.loop(press=True)
        r.loop(15)
        assert r.said[0] == "double press: engage own play"
        if r.robot.fsd.engaged:
            assert r.robot.fsd.trip == Trip.NONE and r.world.mode == Mode.FSD and len(r.said) == 1
        else:
            assert len(r.said) == 2 and r.said[1].startswith("engage refused, ack 6")
