import math
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from stick_rig import LOOP, MS, FakeStick, Planner, Rig, report, wait_for

from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.contract import Ack, Drive, Ended
from pwrdrive.dash_sim.stick import Binding, LiveStick, StickReader, TrimWheel
from pwrdrive.dash_sim.world import DEFAULT_DRIVER, Mode

needs_driver = pytest.mark.skipif(not DEFAULT_DRIVER.exists(), reason="driver.npz is missing")
DOUBLE = "double press: engage own play"


@needs_driver
def test_a_goto_in_the_loop_of_a_wheel_cancel_is_not_allowed():
    with Rig(Planner()) as r:
        r.engage()
        r.loop(20)
        r.acks()
        goto, stance = r.send(c.FSD_GOTO, 200, 250), r.send(c.FSD_STANCE, 40)
        r.loop(press=True)
        assert r.robot.fsd.ended == Ended.DRIVER_TAKEOVER and r.robot.drive == Drive.HUMAN
        assert r.acks() == [(goto, Ack.NOT_ALLOWED), (stance, Ack.APPLIED)]
        assert r.refusals() == [(1, Ack.NOT_ALLOWED, c.Source.CMD)]
        r.loop(10)
        assert not r.robot.fsd.engaged and r.world.mode == Mode.HUMAN
        assert r.robot.fsd.offense == 40


@needs_driver
def test_a_newer_goto_does_not_survive_the_cancel_of_a_pending_one():
    with Rig(Planner()) as r:
        r.until_plan(4)
        first = r.send(c.FSD_GOTO, 200, 250)
        r.loop()
        assert r.robot.fsd.pending is not None and r.acks() == []
        second = r.send(c.FSD_GOTO, 300, 250)
        r.loop(press=True)
        assert r.robot.fsd.pending is None
        r.loop(10)
        assert not r.robot.fsd.engaged
        assert r.acks() == [(first, Ack.NOT_ALLOWED), (second, Ack.NOT_ALLOWED)]


@needs_driver
@pytest.mark.parametrize("seen", [False, True])
def test_a_press_before_unplugging_does_not_pair_with_one_after(seen):
    with Rig(Planner()) as r:
        r.loop(5)
        r.press()
        if seen:
            r.tick()
        r.unplug()
        r.replug()
        r.put()
        r.press()
        r.tick()
        r.loop(10)
        assert r.said == [] and not r.robot.fsd.engaged


@needs_driver
def test_presses_before_unplugging_are_dropped():
    with Rig(Planner()) as r:
        r.loop(5)
        r.press()
        r.press()
        r.unplug()
        r.tick(10)
        assert r.said == [] and not r.robot.fsd.engaged
        r.replug()
        r.loop(10)
        assert r.said == [] and not r.robot.fsd.engaged


@needs_driver
def test_a_press_just_before_unplugging_still_cancels():
    with Rig(Planner()) as r:
        r.loop(5)
        r.engage()
        r.loop(20)
        r.press()
        r.unplug()
        r.tick()
        assert not r.robot.fsd.engaged and r.robot.fsd.ended == Ended.DRIVER_TAKEOVER


@needs_driver
def test_presses_of_a_stale_stream_are_dropped():
    with Rig(Planner()) as r:
        r.loop(5)
        r.press()
        r.press()
        r.now += 100 * MS
        r.tick()
        r.tick(10)
        r.loop(10)
        assert r.said == [] and not r.robot.fsd.engaged


@needs_driver
def test_a_late_loop_cancels_on_an_old_press_but_does_not_engage_on_one():
    with Rig(Planner()) as r:
        r.loop(5)
        r.press()
        r.press()
        for _ in range(8):
            r.now += LOOP
            r.put()
        r.robot.loop()
        r.loop(10)
        assert r.said == [] and not r.robot.fsd.engaged
        r.loop(20)
        r.engage()
        r.loop(20)
        r.press()
        for _ in range(8):
            r.now += LOOP
            r.put()
        r.robot.loop()
        assert not r.robot.fsd.engaged and r.robot.fsd.ended == Ended.DRIVER_TAKEOVER


@needs_driver
def test_without_the_fsd_cap_the_wheel_does_nothing_and_the_stick_drives():
    with Rig(Planner(), fsd_caps=False) as r:
        assert r.robot.caps == 10
        r.loop(5)
        r.loop(press=True)
        r.loop(3)
        r.loop(press=True)
        for _ in range(20):
            r.loop(roll=0.02)
            assert r.robot.drive == Drive.HUMAN and r.world.mode == Mode.HUMAN
        assert r.said == [] and r.robot.fsd.offense == 0 and r.refusals() == []
        r.loop(30, y=1.0)
        assert r.queued()[-1][1] == pytest.approx(-r.top) and r.world.pose()[3] < -0.5


@needs_driver
def test_a_dashboard_engage_between_two_presses_is_cancelled_by_the_second():
    with Rig(Planner()) as r:
        r.until_plan(3)
        r.loop(press=True)
        goto = r.send(c.FSD_GOTO, 200, 250)
        r.loop(6)
        assert r.robot.fsd.engaged and r.acks() == [(goto, Ack.APPLIED)]
        r.loop(press=True)
        assert not r.robot.fsd.engaged and r.robot.fsd.ended == Ended.DRIVER_TAKEOVER
        for _ in range(4):
            r.loop(5)
            r.loop(press=True)
        r.loop(10)
        assert not r.robot.fsd.engaged and r.said == ["press: cancel"]


@needs_driver
def test_a_dashboard_engage_after_the_wheels_own_is_cancelled_by_the_next_press():
    planner = Planner()
    planner.refuse = "no route"
    with Rig(planner) as r:
        r.until_plan(2)
        r.press()
        r.loop(press=True)
        r.loop(2)
        assert r.robot.fsd.pending is None and r.said[-1].startswith("engage refused, ack 6")
        planner.refuse = ""
        goto = r.send(c.FSD_GOTO, 200, 250)
        r.loop(7)
        assert r.robot.fsd.engaged and r.acks() == [(goto, Ack.APPLIED)]
        r.loop(press=True)
        assert not r.robot.fsd.engaged and r.robot.fsd.ended == Ended.DRIVER_TAKEOVER


@needs_driver
def test_a_dashboard_check_pending_between_two_presses_is_cancelled_by_the_second():
    with Rig(Planner()) as r:
        r.until_plan(4)
        r.loop(press=True)
        goto = r.send(c.FSD_GOTO, 200, 250)
        r.loop()
        assert r.robot.fsd.pending is not None
        r.loop(press=True)
        r.loop(10)
        assert not r.robot.fsd.engaged and r.acks() == [(goto, Ack.NOT_ALLOWED)]


class Gate:
    """The reader's lock, with `after` run once when the sim loop's thread first lets go."""

    def __init__(self, lock, after):
        self.lock, self.after, self.owner = lock, after, threading.current_thread()

    def __enter__(self):
        self.lock.acquire()

    def __exit__(self, *_):
        self.lock.release()
        if self.after is not None and threading.current_thread() is self.owner:
            after, self.after = self.after, None
            after()


@needs_driver
def test_axes_and_presses_of_one_loop_are_of_one_moment():
    with Rig(Planner()) as r:
        r.until_plan(4)

        def arrive():
            r.press(y=-0.9)
            r.press(y=-0.9)

        r.reader._lock = Gate(r.reader._lock, arrive)
        r.tick()
        assert r.robot.fsd.pending is None and r.said == []
        r.tick()
        assert r.said == [DOUBLE, "engage refused, ack 1 if it had one: the driver is driving"]
        assert r.world.mask[3] == pytest.approx(r.top * 0.85 / 0.95, rel=1e-4)


@needs_driver
@pytest.mark.parametrize("phase", range(4))
def test_a_60_ms_push_reaches_the_command_queue(phase):
    with Rig() as r:
        r.loop(8 + phase)
        seen = set()
        for y in [-1.0] * 3 + [0.0] * 12:
            r.loop(y=y)
            seen |= {(at, x) for at, x, *_ in r.queued() if x > 0.5 * r.top}
        assert len(seen) == 3 and all(x == pytest.approx(r.top) for _, x in seen)


@needs_driver
def test_fsd_gets_the_live_drivers_commands_as_its_history():
    with Rig() as r:
        turn = r.world.K.max_omega
        r.loop(8)
        assert not np.any(r.world.w["prev"][0])
        for _ in range(20):
            r.loop(y=-1.0, z=-0.5)
            cmd = [r.top, 0.0, turn * 0.45 / 0.95]
            assert r.world.w["prev"][0] == pytest.approx(cmd, rel=1e-3)
            assert r.queued()[-1][1:] == pytest.approx(cmd, rel=1e-3)
        want = [1.0, 0.0, 0.45 / 0.95]
        for k in range(3):
            assert r.world.w["past"][0, k, 3:] == pytest.approx(want, rel=1e-3)
        r.world.set_mode(Mode.FSD)
        assert r.world.w["prev"][0] == pytest.approx(want, rel=1e-3)


def applied(r):
    """The command the robot obeyed in the last tick."""
    at = int(r.world.w["tick"]) - 1
    return next(q for q in reversed(r.queued()) if q[0] <= at)


@needs_driver
@pytest.mark.parametrize("delay", range(1, 11))
def test_every_live_command_arrives_after_the_robots_own_delay(delay):
    with Rig(Planner()) as r:
        r.world.w["delay"][0] = delay
        r.loop(20)
        ys = [0.0] * 12 + [-1.0] * 3 + [0.0] * 9 + [-0.5] + [0.0] * 14 + [-0.8] * 30
        got = []
        for y in ys:
            r.loop(y=y)
            got.append(applied(r)[1] / r.top)
        want = [0.0] * delay + [0.0 if y == 0.0 else (-y - 0.05) / 0.95 for y in ys]
        assert got == pytest.approx(want[: len(ys)], abs=1e-3)
        w = r.world.w
        for _ in range(3):
            r.loop(y=-0.8)
        r.world.set_mode(Mode.FSD)
        for _ in range(20):
            before = int(w["tick"])
            r.world.step()
            newest = r.queued()[-1]
            assert applied(r)[0] <= before and (newest[0] <= before + delay)
            assert not (newest[0] > before and applied(r) == newest)


@needs_driver
def test_a_roll_between_two_loops_is_followed_report_by_report():
    with Rig(Planner(), wheel=TrimWheel(gain=50.0)) as r:
        r.loop(5)
        for r.axis in (0.4, 0.8, -0.79):
            r.put()
        r.tick()
        assert r.robot.fsd.offense == 60


@needs_driver
def test_the_wheel_moved_while_unplugged_does_not_move_the_stance():
    with Rig(Planner()) as r:
        r.loop(5)
        r.unplug()
        r.replug()
        r.axis = 0.0595
        r.put()
        r.tick()
        assert r.robot.fsd.offense == 0
        r.loop(roll=0.0205)
        assert r.robot.fsd.offense == 20


@needs_driver
def test_a_gap_in_the_reports_between_two_loops_does_not_move_the_stance():
    with Rig(Planner()) as r:
        r.loop(5)
        r.now += 101 * MS
        r.axis = 0.0595
        r.put()
        r.robot.loop()
        assert r.robot.fsd.offense == 0
        r.loop(roll=0.0205)
        assert r.robot.fsd.offense == 20


def test_a_stick_that_opens_but_cannot_be_read_is_retried_slowly_and_said_once():
    hid, said = FakeStick(), []
    hid.broken = True
    reader = StickReader(hid, report=said.append, reopen_s=0.02).start()
    try:
        time.sleep(0.2)
        assert 2 <= hid.opened <= 11 and len(said) <= 2, said
        before = len(said)
        hid.broken = False
        hid.reports.put(report())
        assert wait_for(lambda: reader.latest() is not None)
        assert len(said) <= before + 1
        after = len(said)
        hid.broken = True
        assert wait_for(lambda: len(said) == after + 1)
        assert said[-1].startswith("unplugged")
    finally:
        reader.close()


def test_closing_does_not_wait_for_the_reopen_delay():
    hid = FakeStick()
    hid.broken = True
    reader = StickReader(hid, report=lambda _: None, reopen_s=30.0).start()
    assert wait_for(lambda: hid.opened == 1)
    time.sleep(0.05)
    started = time.monotonic()
    reader.close()
    assert time.monotonic() - started < 1.0 and hid.opened == 1


def test_a_sample_is_stale_after_100_ms_and_not_at_100_ms():
    for start in (100 * MS, 300 * MS, 700_123_456, 123_456_789_012_345):
        now = [start]
        hid = FakeStick()
        reader = StickReader(hid, clock=lambda now=now: now[0], report=lambda _: None).start()
        try:
            live = LiveStick(reader, Binding(), clock=lambda now=now: now[0])
            hid.reports.put(report((0.0, -0.5) + (0.0,) * 6))
            assert wait_for(lambda reader=reader: reader.reports == 1)
            now[0] = start + 100 * MS
            assert live().x == pytest.approx(0.5, abs=1e-4)
            now[0] += 1
            assert live().x == 0.0
        finally:
            reader.close()


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_gain_and_window_must_be_finite(bad):
    for field in ("gain", "double_press_s"):
        with pytest.raises(ValueError, match="finite"):
            TrimWheel(**{field: bad})


@pytest.mark.parametrize("flag", ["--stick-stance-gain", "--stick-double-press-s"])
def test_the_command_line_refuses_nan(flag):
    done = subprocess.run([sys.executable, "-m", "pwrdrive.dash_sim", "--stick", f"{flag}=nan"],
                          capture_output=True, text=True, timeout=60)  # fmt: skip
    assert done.returncode == 2 and "finite" in done.stderr, done.stderr


@needs_driver
def test_moving_the_stick_during_the_wheels_own_check_publishes_no_refusal():
    with Rig(Planner()) as r:
        r.until_plan(4)
        r.press()
        r.loop(press=True)
        assert r.robot.fsd.pending is not None and r.said == [DOUBLE]
        r.loop(y=-0.3)
        assert r.robot.fsd.pending is None
        r.loop(20)
        assert not r.robot.fsd.engaged and r.refusals() == []
