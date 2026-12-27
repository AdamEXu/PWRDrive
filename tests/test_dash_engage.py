"""`fsd.engage`: the dashboard's start button does what a double press of the trim wheel does."""

import ntcore
import pytest
from stick_rig import Rig
from test_dash_fsd import BOOT, FIELD, FakePlanner
from test_dash_fsd import Bench as RulesBench
from test_fsd_drive import b, make  # noqa: F401
from test_goals_anywhere import world_loop
from test_late_goals import LOOP_US, take_back

from pwrdrive.core.match import FULL_MATCH_DURATION
from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.commands import Command, CommandHandler
from pwrdrive.dash_sim.contract import Ack, Drive, Ended, Source, Status, Trip
from pwrdrive.dash_sim.fsd import Stick
from pwrdrive.dash_sim.world import DEFAULT_DRIVER, SimWorld
from pwrdrive.fakerobot.dash_feed import CAPS, FSD_CAPS
from pwrdrive.fsd.switch import Rules

needs_driver = pytest.mark.skipif(not DEFAULT_DRIVER.exists(), reason="driver.npz is missing")
ENGAGE = ("fsd.engage",)
GOTO = ("fsd.goto", 600, 400)
REFUSED = (Ack.NOT_ALLOWED, Source.CMD)
MAX_AGE_US = round(c.ENGAGE_MAX_AGE_S * 1e6)


@pytest.fixture(params=["strict", "dash sim", "app"])
def kind(request):
    return request.param


def make_bench(kind, base=Drive.HUMAN, latency=0.0):
    out = RulesBench(base=base, refuses=kind == "strict", latency=latency)
    if kind == "app":
        out.ctl = Rules(FakePlanner(), check_driver=False, refuses=False)
    out.run(0.1)
    return out


@pytest.fixture
def bench(kind):
    return make_bench(kind)


def tap(bench, **kw):
    """The tap's result, waited for if the engage check decides it."""
    step = bench.loop(cmds=[ENGAGE], **kw)
    nonce, acks = bench.nonce, step.acks
    for _ in range(20):
        if acks:
            break
        acks = bench.loop().acks
    ((answered, result),) = acks
    assert answered == nonce
    return Ack(result), step


def wheel(bench, kind, **kw):
    """The double press as each program passes it on."""
    step = bench.loop(**{"engage" if kind == "app" else "checked": True}, **kw)
    bench.run(0.2)
    return step


def state(ctl):
    return ctl.engaged, ctl.trip, ctl.target, ctl.status, ctl.ended, ctl.offense, ctl.value()


def test_it_starts_own_play(bench):
    bench.loop(cmds=[("fsd.stance", 40)])
    assert tap(bench)[0] == Ack.APPLIED
    v = bench.ctl.value()
    assert bench.ctl.drive == Drive.FSD and (v.status, v.trip) == (Status.DRIVING, Trip.NONE)
    assert v.offense == 40


@pytest.mark.parametrize("base", [Drive.HUMAN, Drive.PARKED, Drive.AUTO, Drive.ESTOP, "no inputs"])
def test_it_does_what_the_double_press_does(kind, base):
    results = []
    for by_wheel in (True, False):
        one = make_bench(kind, Drive.HUMAN if base == "no inputs" else base)
        one.inputs_ok = base != "no inputs"
        one.run(0.1)
        if by_wheel:
            step = wheel(one, kind)
        else:
            ack, step = tap(one)
            assert ack == (Ack.APPLIED if base == Drive.HUMAN else Ack.NOT_ALLOWED)
            one.run(0.2)
        assert one.ctl.engaged == (base == Drive.HUMAN)
        results.append((state(one.ctl), one.ctl.drive, [r for r, _ in step.refusals]))
    assert results[0] == results[1]


def test_the_engage_check_refuses_it_where_it_refuses_the_double_press():
    bench = make_bench("strict")
    bench.planner.refuse = "contact kind 1 in 0.10 s"
    assert tap(bench)[0] == Ack.ENGAGE_REFUSED
    assert not bench.ctl.engaged and bench.planner.checks == [(None, Trip.NONE)]


@pytest.mark.parametrize("trip", ["own play", "errand", "go to then stop"])
def test_while_self_driving_it_changes_nothing(bench, trip):
    if trip != "go to then stop":
        bench.loop(engage=True)
    if trip != "own play":
        bench.goto_engaged()
        bench.run(0.1)
    bench.loop(cmds=[("fsd.stance", -30)])
    before, by = state(bench.ctl), bench.ctl.engaged_by
    ack, step = tap(bench)
    assert ack == Ack.APPLIED and not step.engaged and step.refusals == []
    assert state(bench.ctl) == before and bench.ctl.engaged_by == by


@pytest.mark.parametrize("base", [Drive.PARKED, Drive.AUTO])
def test_a_refused_one_is_not_kept_until_the_robot_is_enabled(kind, base):
    bench = make_bench(kind, base)
    assert tap(bench)[0] == Ack.NOT_ALLOWED
    bench.base = Drive.HUMAN
    bench.run(2.0)
    assert not bench.ctl.engaged


@pytest.mark.parametrize("base", [Drive.PARKED, Drive.AUTO])
def test_one_sent_before_the_robot_was_enabled_does_not_start_it_after(kind, base):
    bench = make_bench(kind, base)
    sent = bench.nt_now - LOOP_US
    bench.base = Drive.HUMAN
    ack, step = tap(bench, sent=sent)
    assert ack == Ack.NOT_ALLOWED and step.refusals == [REFUSED]
    bench.run(0.5)
    assert not bench.ctl.engaged
    assert tap(bench)[0] == Ack.APPLIED and bench.ctl.engaged


def test_one_sent_while_self_driving_does_not_start_it_again_after_the_end(bench):
    bench.goto_engaged()
    bench.run(0.1)
    sent = bench.nt_now - 2 * LOOP_US
    bench.loop(cmds=[("fsd.clear",)])
    assert not bench.ctl.engaged
    assert tap(bench, sent=sent)[0] == Ack.NOT_ALLOWED and not bench.ctl.engaged
    assert tap(bench)[0] == Ack.APPLIED and bench.ctl.engaged


@pytest.mark.parametrize(("age", "result"), [
    (MAX_AGE_US, Ack.APPLIED), (MAX_AGE_US + 1, Ack.NOT_ALLOWED), (60_000_000, Ack.NOT_ALLOWED),
])  # fmt: skip
def test_an_old_one_does_not_start_it_though_nothing_happened_since(bench, age, result):
    bench.run(2.0)
    ack, step = tap(bench, sent=bench.nt_now - age)
    assert ack == result and step.refusals == ([] if result == Ack.APPLIED else [REFUSED])
    bench.run(0.5)
    assert bench.ctl.engaged == (result == Ack.APPLIED)


@pytest.mark.parametrize("how", ["stick", "cancel"])
def test_one_from_before_a_takeover_does_not_undo_it(bench, how):
    assert tap(bench)[0] == Ack.APPLIED
    last = take_back(bench, how)
    ack, step = tap(bench, sent=last)
    assert ack == Ack.NOT_ALLOWED and step.refusals == [REFUSED] and not bench.ctl.engaged
    assert tap(bench, sent=last + 1)[0] == Ack.APPLIED and bench.ctl.engaged


@pytest.mark.parametrize("stick", [Stick(0.3), Stick(1.0), Stick(button=True)])
def test_a_held_stick_refuses_it_as_it_does_a_goal(bench, stick):
    bench.run(0.2, stick=stick)
    ack, step = tap(bench, stick=stick)
    assert ack == Ack.NOT_ALLOWED and step.refusals == [REFUSED]
    bench.run(0.5)
    assert not bench.ctl.engaged


def test_the_stick_takes_over_after_it(bench):
    tap(bench)
    for _ in range(4):
        bench.loop(stick=Stick(0.3))
        assert bench.ctl.engaged
    bench.loop(stick=Stick(0.3))
    assert not bench.ctl.engaged and bench.ctl.ended == Ended.DRIVER_TAKEOVER
    bench.run(0.5)
    assert not bench.ctl.engaged


def test_a_cancel_in_the_same_loop_wins(bench):
    assert tap(bench, cancel=True)[0] == Ack.NOT_ALLOWED and not bench.ctl.engaged


def test_it_replaces_a_goal_still_being_checked():
    bench = make_bench("strict", latency=0.1)
    bench.loop(cmds=[GOTO])
    goal = bench.nonce
    bench.loop(cmds=[ENGAGE])
    bench.run(0.3)
    assert [a for _, a in bench.acks] == [[goal, Ack.NOT_ALLOWED], [bench.nonce, Ack.APPLIED]]
    assert bench.ctl.engaged and bench.ctl.trip == Trip.NONE


def test_the_checks_every_command_goes_through():
    h = CommandHandler(BOOT, True, FIELD)
    value = [str(BOOT), "7", "fsd.engage"]
    assert h.check([*value, "1"], []) == [7, Ack.BAD_ARGUMENTS]
    value[1] = "8"
    assert h.check(value, [], 5) == Command(8, "fsd.engage", (), 5)
    assert h.check(value, []) == [8, Ack.NOT_ALLOWED]
    assert h.check([str(BOOT + 1), "9", "fsd.engage"], []) == [9, Ack.WRONG_BOOT_ID]
    assert CommandHandler(BOOT).check(value, []) == [8, Ack.UNKNOWN_COMMAND]


def test_the_capability_bit():
    assert c.CAP_FSD_ENGAGE == 32 and c.CAPS_ALL == 63
    assert FSD_CAPS & c.CAP_FSD_ENGAGE and not CAPS & c.CAP_FSD_ENGAGE


# the app


@pytest.mark.build("box")
def test_in_the_app(b):  # noqa: F811
    assert b.send(*ENGAGE) == [Ack.APPLIED]
    assert b.engaged and b.drive == Drive.FSD and b.fsd.trip == Trip.NONE
    b.run(30)
    assert b.send(*ENGAGE) == [Ack.APPLIED] and b.engaged
    b.press()
    assert not b.engaged and b.fsd.ended == Ended.DRIVER_TAKEOVER
    b.run(30)
    assert b.send(*ENGAGE) == [Ack.APPLIED] and b.engaged
    b.m.stick.axes[1] = -1.0
    b.run(2)
    assert not b.engaged and b.fsd.ended == Ended.DRIVER_TAKEOVER
    assert b.send(*ENGAGE) == [Ack.NOT_ALLOWED]
    b.m.stick.axes[1] = 0.0
    b.run(30)
    assert not b.engaged


@pytest.mark.build("box")
def test_in_the_app_a_replay_and_another_boot_start_nothing(b):  # noqa: F811
    b.send(*ENGAGE)
    b.press()
    assert not b.engaged
    for boot, nonce, result in ((b.m.feed.boot, b.nonce, 1), (b.m.feed.boot + 1, 900, 4)):
        b.cmd.set([str(boot), str(nonce), *ENGAGE], ntcore._now())
        b.run()
        assert [list(v.value) for v in b.acks.readQueue()] == [[nonce, result]]
        assert not b.engaged
    assert b.refusals() == []


@pytest.mark.build("box")
def test_in_the_app_an_old_one_is_refused(b):  # noqa: F811
    b.nonce += 1
    b.cmd.set([str(b.m.feed.boot), str(b.nonce), *ENGAGE], ntcore._now() - MAX_AGE_US - 1)
    b.run()
    assert [list(v.value) for v in b.acks.readQueue()] == [[b.nonce, Ack.NOT_ALLOWED]]
    assert not b.engaged and b.refusals() == [(1, Ack.NOT_ALLOWED, Source.CMD)]
    assert b.m.said[-1][1] == "self-driving refused: the dashboard's command came too late"


@pytest.mark.build("box")
@pytest.mark.parametrize("when", ["disabled", "AUTO", "tipped", "match over"])
def test_in_the_app_it_is_refused_where_the_double_press_is(make, when):  # noqa: F811
    app = make()
    app.run(5)
    if when == "AUTO":
        app.m.sim.start_match()
        app.run(3)
    elif when == "tipped":
        app.teleop()
        app.place(8.0, 4.0, tilt=3.0)
        app.run()
    elif when == "match over":
        app.teleop()
        app.skip_to(FULL_MATCH_DURATION)
        app.run(10)
    drive = {"disabled": Drive.PARKED, "AUTO": Drive.AUTO, "tipped": Drive.HUMAN,
             "match over": Drive.PARKED}[when]  # fmt: skip
    assert app.drive == drive
    assert app.send(*ENGAGE) == [Ack.NOT_ALLOWED] and not app.engaged
    said = app.m.said[-1][1]
    app.press(gap=8)
    assert not app.engaged and app.m.said[-1][1] == said
    assert app.refusals() == [(1, Ack.NOT_ALLOWED, Source.CMD),
                              (2, Ack.NOT_ALLOWED, Source.OWN_CONTROL)]  # fmt: skip


@pytest.mark.build("box")
def test_without_self_driving_the_app_does_not_know_it(make):  # noqa: F811
    app = make(fsd=False)
    app.run(3)
    assert app.send(*ENGAGE) == [Ack.UNKNOWN_COMMAND]


# the dash sim


@needs_driver
def test_on_the_dash_sim_with_a_stick():
    with Rig(seed=3) as r:
        r.loop(5)
        first = r.send(*ENGAGE)
        r.loop()
        assert r.robot.fsd.engaged and r.acks() == [(first, Ack.APPLIED)]
        r.loop(30)
        r.loop(press=True)
        assert not r.robot.fsd.engaged and r.robot.fsd.ended == Ended.DRIVER_TAKEOVER
        r.loop(30)
        second = r.send(*ENGAGE)
        r.loop()
        r.loop(y=-1.0)
        assert not r.robot.fsd.engaged and r.acks() == [(second, Ack.APPLIED)]


@needs_driver
@pytest.mark.parametrize("age", [0, MAX_AGE_US + 1_000_000])
def test_the_simulated_driver_lets_go_for_a_fresh_one_only(age):
    robot, _, run = world_loop(SimWorld("2026", seed=0), "HUMAN:9999")
    cmd = robot.inst.getStringArrayTopic(c.CMD).publish(ntcore.PubSubOptions(sendAll=True))
    run(50)
    cmd.set([str(robot.boot), "1", *ENGAGE], ntcore._now() - age)
    run(3)
    engaged = robot.fsd.engaged
    cmd.close()
    robot.close()
    ntcore.NetworkTableInstance.destroy(robot.inst)
    assert engaged == (age == 0)


@needs_driver
def test_without_the_fsd_caps_the_dash_sim_does_not_know_it():
    with Rig(seed=3, fsd_caps=False) as r:
        nonce = r.send(*ENGAGE)
        r.loop(2)
        assert r.acks() == [(nonce, Ack.UNKNOWN_COMMAND)]
        assert not r.robot.caps & c.CAP_FSD_ENGAGE
