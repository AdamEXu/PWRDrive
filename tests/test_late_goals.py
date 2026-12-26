"""An `fsd.goto` sent before the driver took over or cancelled, that arrives after it."""

import ntcore
import pytest
from stick_rig import Rig
from test_dash_fsd import Bench as GotoBench
from test_dash_fsd import FakePlanner
from test_fsd_drive import b, make  # noqa: F401
from test_goals_anywhere import world_loop

from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.contract import Ack, Drive, Ended, Source, Trip
from pwrdrive.dash_sim.fsd import CENTRED, Stick
from pwrdrive.dash_sim.world import DEFAULT_DRIVER, SimWorld
from pwrdrive.fsd.switch import Rules

needs_driver = pytest.mark.skipif(not DEFAULT_DRIVER.exists(), reason="driver.npz is missing")
GOTO = ("fsd.goto", 600, 400)
REFUSED = (Ack.NOT_ALLOWED, Source.CMD)
LOOP_US = 20_000


@pytest.fixture(params=["strict", "dash sim", "app"])
def bench(request):
    out = GotoBench(refuses=request.param == "strict")
    if request.param == "app":
        out.ctl = Rules(FakePlanner(), check_driver=False, refuses=False)
    out.run(0.1)
    return out


def take_back(bench, how) -> int:
    """Our driver ends FSD and lets go. The NT time of the last loop in which they had the robot."""
    assert bench.ctl.engaged
    if how == "stick":
        for stick in (Stick(1.0), Stick(0.3), Stick(0.1)):
            bench.loop(stick=stick)
        last = bench.nt_now - LOOP_US
        bench.loop(stick=CENTRED)
    else:
        bench.loop(cancel=True)
        last = bench.nt_now - LOOP_US
    assert not bench.ctl.engaged and bench.ctl.ended == Ended.DRIVER_TAKEOVER
    return last


@pytest.mark.parametrize("how", ["stick", "cancel"])
@pytest.mark.parametrize("before_us", [0, 1, 500_000])
def test_a_goal_from_before_the_driver_had_the_robot_does_not_engage(bench, how, before_us):
    bench.goto_engaged()
    last = take_back(bench, how)
    step = bench.loop(cmds=[GOTO], sent=last - before_us)
    assert step.acks == [[bench.nonce, Ack.NOT_ALLOWED]] and step.refusals == [REFUSED]
    bench.run(0.5)
    assert not bench.ctl.engaged


@pytest.mark.parametrize("how", ["stick", "cancel"])
def test_a_goal_from_after_it_engages(bench, how):
    bench.goto_engaged()
    last = take_back(bench, how)
    step = bench.loop(cmds=[GOTO], sent=last + 1)
    bench.run(0.1)
    assert bench.ctl.engaged and step.refusals == []
    assert bench.acks[-1][1] == [bench.nonce, Ack.APPLIED]


@pytest.mark.parametrize("own", [True, False])
def test_an_old_goal_does_not_redirect_the_trip_engaged_after_it(bench, own):
    bench.goto_engaged()
    last = take_back(bench, "cancel")
    if own:
        bench.loop(engage=True)
        assert bench.ctl.engaged
    else:
        bench.goto_engaged(900, 300)
    bench.run(0.1)
    trip, target = bench.ctl.trip, bench.ctl.target
    step = bench.loop(cmds=[GOTO], sent=last)
    assert step.acks == [[bench.nonce, Ack.NOT_ALLOWED]] and step.refusals == [REFUSED]
    assert bench.ctl.engaged and (bench.ctl.trip, bench.ctl.target) == (trip, target)
    step = bench.loop(cmds=[GOTO])
    assert step.acks == [[bench.nonce, Ack.APPLIED]] and bench.ctl.target.x == 6.0


def test_a_goal_during_a_trip_engaged_with_the_stick_off_centre_is_not_late(bench):
    bench.goto_engaged()
    bench.loop(stick=Stick(1.0))
    rest = Stick(0.1)
    bench.loop(stick=rest)
    bench.loop(stick=rest, engage=True)
    for _ in range(5):
        bench.loop(stick=rest)
    assert bench.ctl.engaged and bench.ctl.hands_on
    step = bench.loop(stick=rest, cmds=[GOTO], sent=bench.nt_now - 50_000)
    assert step.acks == [[bench.nonce, Ack.APPLIED]] and bench.ctl.trip == Trip.ERRAND


def test_a_late_goal_leaves_the_newer_one_waiting_for_its_plan():
    bench = GotoBench(refuses=True, latency=0.1)
    bench.loop(engage=True)
    last = take_back(bench, "cancel")
    bench.loop(cmds=[("fsd.goto", 900, 300)])
    fresh = bench.nonce
    assert bench.loop(cmds=[GOTO], sent=last).acks == [[bench.nonce, Ack.NOT_ALLOWED]]
    bench.run(0.3)
    assert bench.ctl.engaged and bench.ctl.target.x == 9.0
    assert bench.acks[-1][1] == [fresh, Ack.APPLIED]


def test_a_tap_right_after_a_clear_engages(bench):
    bench.goto_engaged()
    sent = bench.nt_now - 5_000
    bench.loop(cmds=[("fsd.clear",)], sent=sent)
    assert not bench.ctl.engaged and bench.ctl.ended == Ended.CLEARED
    step = bench.loop(cmds=[GOTO], sent=sent + 1)
    bench.run(0.1)
    assert bench.ctl.engaged and step.refusals == []


def test_a_late_goal_that_comes_while_the_stick_is_held_is_kept_for_the_drivers_engage():
    for ctl in (None, Rules(FakePlanner(), check_driver=False, refuses=False)):
        bench = GotoBench(refuses=False)
        bench.ctl = ctl or bench.ctl
        sent = bench.nt_now
        bench.run(0.2, stick=Stick(0.3))
        step = bench.loop(stick=Stick(0.3), cmds=[GOTO], sent=sent)
        assert step.acks == [[bench.nonce, Ack.APPLIED]] and step.refusals == []
        bench.loop(stick=Stick(0.3), engage=True)
        assert bench.ctl.engaged and bench.ctl.target.x == 6.0


# over NetworkTables


class Wire:
    """`/dash/cmd`, `/dash/ack` and `/dash/fsd/refusal` as a dashboard has them."""

    def __init__(self, inst, boot):
        opts = ntcore.PubSubOptions(sendAll=True, pollStorage=1000, keepDuplicates=True)
        self.boot, self.nonce = str(boot), 5000
        self.cmd = inst.getStringArrayTopic(c.CMD).publish(opts)
        self.ack = inst.getIntegerArrayTopic(c.ACK).subscribe([], opts)
        self.refusal = inst.getRawTopic(c.FSD_REFUSAL).subscribe(
            c.TOPICS[c.FSD_REFUSAL].type_string, b"", opts)  # fmt: skip

    def close(self):
        for handle in (self.cmd, self.ack, self.refusal):
            handle.close()

    def check_a_late_goal_and_its_replay(self, sent, loop):
        self.nonce += 1
        value = [self.boot, str(self.nonce), *map(str, GOTO)]
        self.cmd.set(value, sent)
        loop()
        (ack,), (refusal,) = self.ack.readQueue(), self.refusal.readQueue()
        assert list(ack.value) == [self.nonce, 1]
        assert bytes(refusal.value) == bytes((1, 1, 1)) and refusal.time == ack.time
        self.cmd.set(value, ntcore._now())
        loop()
        (ack,) = self.ack.readQueue()
        assert list(ack.value) == [self.nonce, 1] and self.refusal.readQueue() == []


@needs_driver
def test_what_the_dash_sim_answers_a_late_goal_and_its_replay():
    with Rig(seed=3) as r:
        wire = Wire(r.inst, r.robot.boot)
        r.engage()
        r.loop(30)
        old = ntcore._now()
        r.loop(press=True)
        wire.check_a_late_goal_and_its_replay(old, r.loop)
        assert not r.robot.fsd.engaged
        wire.close()


@pytest.mark.build("box")
def test_what_the_app_answers_a_late_goal_and_its_replay(b):  # noqa: F811
    wire = Wire(b.inst, b.m.feed.boot)
    b.engage()
    b.run(30)
    old = ntcore._now()
    b.press()
    wire.check_a_late_goal_and_its_replay(old, b.run)
    assert not b.engaged
    wire.close()


@needs_driver
@pytest.mark.parametrize("how", ["stick", "wheel"])
def test_on_the_dash_sim(how):
    with Rig(seed=3) as r:

        def arrives(sent, x):
            r.nonce += 1
            r.cmd.set([str(r.robot.boot), str(r.nonce), c.FSD_GOTO, str(x), "250"], sent)
            r.loop()
            return r.acks()

        def take_back():
            if how == "stick":
                r.loop(y=-1.0)
                r.loop(2, y=-0.1)
                r.loop()
            else:
                r.loop(press=True)
            assert not r.robot.fsd.engaged and r.robot.fsd.ended == Ended.DRIVER_TAKEOVER

        r.loop(5)
        r.engage()
        r.loop(30)
        old = ntcore._now()
        take_back()
        assert arrives(old, 200) == [(r.nonce, Ack.NOT_ALLOWED)]
        r.loop(10)
        assert not r.robot.fsd.engaged and r.refusals() == [(1, Ack.NOT_ALLOWED, Source.CMD)]
        r.loop(30)
        r.engage()
        assert arrives(old, 200) == [(r.nonce, Ack.NOT_ALLOWED)]
        assert r.robot.fsd.engaged and r.robot.fsd.trip == Trip.NONE
        r.loop(30)
        take_back()
        arrives(ntcore._now(), 300)
        r.loop(6)
        assert r.robot.fsd.engaged and r.robot.fsd.value().x_cm == 300


@needs_driver
def test_on_the_dash_sim_a_lagging_loop_clock_does_not_let_an_old_goal_in():
    with Rig(seed=3) as r:
        behind = ntcore._now() - 5_000_000
        r.robot.now = lambda: behind
        r.loop(5)
        r.engage()
        r.loop(30)
        old = ntcore._now()
        r.loop(press=True)
        r.nonce += 1
        r.cmd.set([str(r.robot.boot), str(r.nonce), c.FSD_GOTO, "200", "250"], old)
        r.loop(10)
        assert not r.robot.fsd.engaged and r.acks() == [(r.nonce, Ack.NOT_ALLOWED)]


@needs_driver
def test_the_simulated_driver_lets_go_for_a_tap_however_long_it_took():
    robot, _, run = world_loop(SimWorld("2026", seed=0), "HUMAN:9999")
    cmd = robot.inst.getStringArrayTopic(c.CMD).publish(ntcore.PubSubOptions(sendAll=True))
    sent = ntcore._now()
    run(500, until=lambda: robot.fsd.driven_at > sent)
    assert robot.fsd.driven_at > sent
    cmd.set([str(robot.boot), "1", c.FSD_GOTO, "800", "400"], sent)
    run(10)
    assert robot.fsd.engaged


@pytest.mark.build("box")
@pytest.mark.parametrize("how", ["stick", "wheel", "key"])
def test_in_the_app(b, how):  # noqa: F811
    def arrives(sent, x):
        b.nonce += 1
        b.cmd.set([str(b.m.feed.boot), str(b.nonce), c.FSD_GOTO, str(x), "400"], sent)
        b.run()
        return [list(v.value) for v in b.acks.readQueue()]

    def take_back():
        if how == "stick":
            b.m.stick.axes[1] = -1.0
            b.run(2)
            b.m.stick.axes[1] = 0.0
            b.run(2)
        elif how == "wheel":
            b.press()
        else:
            b.m.switch.toggle()
            b.run()
        assert not b.engaged and b.fsd.ended == Ended.DRIVER_TAKEOVER

    b.engage()
    b.run(30)
    old = ntcore._now()
    take_back()
    assert arrives(old, 700) == [[b.nonce, Ack.NOT_ALLOWED]]
    b.run(10)
    assert not b.engaged and b.drive == Drive.HUMAN
    assert b.refusals() == [(1, Ack.NOT_ALLOWED, Source.CMD)]
    assert b.m.said[-1][1] == "goal refused: it was sent before you took over or cancelled"
    b.run(30)
    b.engage()
    assert arrives(old, 700) == [[b.nonce, Ack.NOT_ALLOWED]]
    assert b.engaged and b.fsd.trip == Trip.NONE
    b.run(30)
    take_back()
    assert arrives(ntcore._now(), 800) == [[b.nonce, Ack.APPLIED]]
    assert b.engaged and b.fsd.x_cm == 800


def goal(app, sent) -> list[list[int]]:
    app.nonce += 1
    app.cmd.set([str(app.m.feed.boot), str(app.nonce), c.FSD_GOTO, "700", "400"], sent)
    app.run()
    return [list(v.value) for v in app.acks.readQueue()]


def call_off(app, how):
    if how == "wheel":
        app.press()
    else:
        app.m.switch.toggle()
        app.run()


@pytest.fixture
def waiting(make):  # noqa: F811
    """Self-driving was on when the app was reset, and is to come on again with the match."""
    app = make(practice_drive=True, strict_auto_lockout=False)
    app.run(5)
    app.engage()
    app.run(30)
    app.m.reset()
    app.run(3)
    assert not app.engaged and app.m.switch.wanted and app.drive == Drive.HUMAN
    return app


@pytest.mark.build("box")
@pytest.mark.parametrize("how", ["key", "wheel"])
def test_calling_off_the_engage_after_a_reset_is_a_cancel(waiting, how):
    app, old = waiting, ntcore._now()
    call_off(app, how)
    assert goal(app, old) == [[app.nonce, Ack.NOT_ALLOWED]]
    assert not app.engaged and app.refusals() == [(1, Ack.NOT_ALLOWED, Source.CMD)]
    app.m.sim.start_match()
    app.run(10)
    assert not app.engaged
    assert goal(app, ntcore._now()) == [[app.nonce, Ack.APPLIED]] and app.engaged


@pytest.mark.build("box")
@pytest.mark.parametrize("how", ["key", "wheel"])
def test_a_cancel_of_a_goal_taken_while_waiting_also_calls_off_the_wait(waiting, how):
    app = waiting
    assert goal(app, ntcore._now()) == [[app.nonce, Ack.APPLIED]] and app.engaged
    app.run(30)
    call_off(app, how)
    assert not app.engaged and app.fsd.ended == Ended.DRIVER_TAKEOVER
    app.m.sim.start_match()
    app.run(10)
    assert not app.engaged


@pytest.mark.build("box")
def test_two_presses_while_waiting_still_engage(waiting):
    waiting.engage()


@pytest.mark.build("box")
def test_without_a_cancel_it_engages_when_the_match_starts(waiting):
    waiting.m.sim.start_match()
    waiting.run(3)
    assert waiting.engaged
