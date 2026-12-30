"""`fsd.cancel`: the dashboard's stop button does what a single press of the trim wheel does."""

import ntcore
import pytest
from stick_rig import Rig
from test_dash_engage import MAX_AGE_US, kind, make_bench, needs_driver, state  # noqa: F401
from test_dash_fsd import BOOT, FIELD
from test_fsd_drive import b, make  # noqa: F401
from test_goals_anywhere import world_loop
from test_late_goals import LOOP_US, waiting  # noqa: F401

from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.commands import Command, CommandHandler
from pwrdrive.dash_sim.contract import Ack, Drive, Ended, Source, Trip
from pwrdrive.dash_sim.fsd import CENTRED, Stick
from pwrdrive.dash_sim.world import SimWorld
from pwrdrive.fakerobot.dash_feed import CAPS, FSD_CAPS

CANCEL, ENGAGE, GOTO = ("fsd.cancel",), ("fsd.engage",), ("fsd.goto", 600, 400)
OK, NO = Ack.APPLIED, Ack.NOT_ALLOWED
STARTS = ["wheel", "fsd.engage", "fsd.goto", "errand"]


@pytest.fixture
def bench(kind):  # noqa: F811
    return make_bench(kind)


def start(bench, how):
    """FSD on by `how`. The time the command that started it was sent, or of the loop before."""
    sent = bench.nt_now - LOOP_US
    if how in ("wheel", "errand"):
        bench.loop(engage=True)
    else:
        sent = bench.nt_now - 5_000
        bench.loop(cmds=[ENGAGE if how == "fsd.engage" else GOTO])
    for _ in range(10):
        bench.loop()
    if how == "errand":
        bench.loop(cmds=[GOTO])
        assert bench.ctl.trip == Trip.ERRAND
    assert bench.ctl.engaged
    return sent


def send(bench, *cmds, **kw):
    """A loop that reads each (command, time it was sent), and every ack by command."""
    parsed = [bench.cmd(*cmd, sent=sent) for cmd, sent in cmds]
    inner, bench.ctl.step = bench.ctl.step, lambda inp, _: inner(inp, parsed)
    try:
        step = bench.loop(**kw)
    finally:
        del bench.ctl.step
    acks = dict(step.acks)
    for _ in range(20):
        if len(acks) == len(cmds):
            break
        acks |= dict(bench.loop().acks)
    return [acks[cmd.nonce] for cmd in parsed], step


def cancel(bench, sent=None, **kw):
    ((ack,), step) = send(bench, (CANCEL, bench.nt_now - 5_000 if sent is None else sent), **kw)
    return ack, step


@pytest.mark.parametrize("stick", [CENTRED, Stick(0.1), Stick(0.3)])
@pytest.mark.parametrize("how", STARTS)
def test_it_does_what_the_single_press_does(kind, how, stick):  # noqa: F811
    results = []
    for by_wheel in (True, False):
        one = make_bench(kind)
        start(one, how)
        one.loop(cmds=[("fsd.stance", 40)])
        if by_wheel:
            step = one.loop(cancel=True, stick=stick)
        else:
            ack, step = cancel(one, stick=stick)
            assert ack == OK
        assert (step.ended, step.takeover, step.refusals) == (Ended.DRIVER_TAKEOVER, True, [])
        seen = [(state(one.ctl), one.ctl.drive, one.ctl.mask)]
        for held in (stick, stick, CENTRED, CENTRED):
            one.loop(stick=held)
            seen.append((state(one.ctl), one.ctl.drive, one.ctl.mask, one.ctl.hands_on))
        results.append(seen)
    assert results[0] == results[1]
    assert not one.ctl.engaged and one.ctl.drive == Drive.HUMAN and one.ctl.target is None
    one.run(3.0)
    assert not one.ctl.engaged


@pytest.mark.parametrize("base", [Drive.HUMAN, Drive.PARKED, Drive.AUTO, Drive.ESTOP, "no inputs"])
@pytest.mark.parametrize("stick", [CENTRED, Stick(1.0)])
def test_with_self_driving_off_it_changes_nothing(kind, base, stick):  # noqa: F811
    bench = make_bench(kind, Drive.HUMAN if base == "no inputs" else base)
    bench.inputs_ok = base != "no inputs"
    bench.run(0.2, stick=stick)
    before = state(bench.ctl), bench.ctl.drive, bench.ctl.hands_on
    ack, step = cancel(bench, stick=stick)
    assert ack == OK and step.ended is None and step.refusals == []
    assert (state(bench.ctl), bench.ctl.drive, bench.ctl.hands_on) == before


def test_neither_the_stick_nor_missing_inputs_refuse_it(bench):
    start(bench, "wheel")
    bench.inputs_ok = False
    ack, step = cancel(bench, stick=Stick(0.3, button=True))
    assert ack == OK and not bench.ctl.engaged


@pytest.mark.parametrize("cmd", [ENGAGE, GOTO])
def test_it_ends_an_engage_still_being_checked(cmd):
    bench = make_bench("strict", latency=0.1)
    bench.loop(cmds=[cmd])
    asked = bench.nonce
    assert bench.ctl.pending is not None
    ack, step = cancel(bench)
    assert ack == OK and [asked, NO] in step.acks and step.ended is None
    bench.run(0.5)
    assert not bench.ctl.engaged


@pytest.mark.parametrize("how", STARTS)
def test_a_late_one_stops_the_session_it_was_sent_in_and_no_newer_one(kind, how):  # noqa: F811
    for after_us, ack in ((-1_000_000, NO), (-1, NO), (0, OK), (1, OK)):
        bench = make_bench(kind)
        bench.run(2.0)
        began = start(bench, how) + (1 if how in ("wheel", "errand") else 0)
        bench.run(5.0)
        before = state(bench.ctl)
        got, step = cancel(bench, began + after_us)
        assert got == ack and step.refusals == []
        assert bench.ctl.engaged == (ack == NO)
        assert ack == OK or state(bench.ctl) == before


def test_one_from_an_older_session_does_not_end_the_newer(bench):
    start(bench, "fsd.goto")
    old = bench.nt_now - 5_000
    bench.loop(cancel=True)
    bench.run(0.2)
    start(bench, "fsd.engage")
    assert cancel(bench, old)[0] == NO and bench.ctl.engaged
    assert cancel(bench)[0] == OK and not bench.ctl.engaged


def test_a_new_goal_is_not_a_new_session(bench):
    start(bench, "wheel")
    sent = bench.nt_now
    bench.run(0.1)
    bench.loop(cmds=[GOTO])
    bench.run(0.1)
    assert cancel(bench, sent)[0] == OK and not bench.ctl.engaged


@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize("cmd", [ENGAGE, GOTO])
def test_in_one_loop_the_newer_tap_decides(kind, cmd, on):  # noqa: F811
    for order in ("cancel last", "cancel first", "cancel first, arrives last",
                  "cancel last, arrives first", "same time"):  # fmt: skip
        bench = make_bench(kind)
        if on:
            start(bench, "wheel")
        bench.run(1.0)
        early, late = bench.nt_now - 400_000, bench.nt_now - 100_000
        stop = early if order.startswith("cancel first") else late
        go = early if order.startswith("cancel last") else late
        cmds = [(CANCEL, stop), (cmd, go)]
        if order in ("cancel last", "cancel first, arrives last"):
            cmds.reverse()
        acks, _ = send(bench, *cmds)
        bench.run(0.5)
        newer_start = order == "cancel first"
        # With FSD on, a start that arrives before the cancel is part of what the cancel ends.
        if order == "cancel first, arrives last":
            newer_start = not on
        assert bench.ctl.engaged == newer_start, order
        assert acks[[x for x, _ in cmds].index(CANCEL)] == (
            NO if order == "cancel first, arrives last" and not on else OK
        ), order


def test_a_start_from_before_it_that_arrives_after_it_is_refused(bench):
    bench.run(0.5)
    sent = bench.nt_now
    cancel(bench, sent)
    for cmd in (ENGAGE, GOTO):
        (ack,), step = send(bench, (cmd, sent))
        assert ack == NO and step.refusals == [(NO, Source.CMD)] and not bench.ctl.engaged


@pytest.mark.parametrize("press", ["engage", "checked"])
def test_it_wins_over_a_wheel_engage_of_the_same_loop_unless_it_is_older(kind, press):  # noqa: F811
    for before_us, engaged in ((5_000, False), (LOOP_US - 1, False), (LOOP_US, True)):
        bench = make_bench(kind)
        ack, step = cancel(bench, bench.nt_now - before_us, **{press: True})
        assert ack == OK and step.refusals == ([] if engaged else [(NO, Source.OWN_CONTROL)])
        bench.run(0.3)
        assert bench.ctl.engaged == engaged


@pytest.mark.parametrize("how", STARTS)
def test_one_from_the_future_stops_and_blocks_no_later_start(bench, how):
    start(bench, how)
    assert cancel(bench, bench.nt_now + 60_000_000)[0] == OK and not bench.ctl.engaged
    bench.loop()
    assert send(bench, (ENGAGE, bench.nt_now - 5_000))[0] == [OK] and bench.ctl.engaged


@pytest.mark.parametrize("cmd", [ENGAGE, GOTO])
@pytest.mark.parametrize(("stop", "go", "engaged"), [
    (50_000, 50_000, False), (50_000, 49_999, False), (50_000, 50_001, True),
    (50_000, -5_000, False), (-5_000, 50_000, True),
])  # fmt: skip
def test_two_taps_with_clocks_ahead_in_one_loop(bench, cmd, stop, go, engaged):
    now = bench.nt_now
    acks, _ = send(bench, (CANCEL, now + stop), (cmd, now + go))
    assert acks == [OK, OK if engaged else NO] and bench.ctl.engaged == engaged


def test_a_cancel_read_with_a_start_from_the_future_stops_it(bench):
    now = bench.nt_now
    acks, _ = send(bench, (ENGAGE, now + 60_000_000), (CANCEL, now - 5_000))
    assert acks[1] == OK and not bench.ctl.engaged


def test_a_start_from_the_future_can_be_stopped(bench):
    send(bench, (ENGAGE, bench.nt_now + 60_000_000))
    bench.run(0.1)
    assert bench.ctl.engaged
    assert cancel(bench)[0] == OK and not bench.ctl.engaged


def test_after_the_clock_went_back_it_still_stops(bench):
    start(bench, "wheel")
    bench.run(1.0)
    bench.loops -= 40
    now = bench.nt_now
    bench.loop()
    assert cancel(bench, now - 5_000_000)[0] == OK and not bench.ctl.engaged


@pytest.mark.parametrize("cmd", [ENGAGE, GOTO, "wheel"])
def test_starting_again_with_the_stick_centred_takes_no_wait(bench, cmd):
    start(bench, "wheel")
    sent = bench.nt_now - 5_000
    cancel(bench, sent)
    if cmd == "wheel":
        bench.loop(engage=True)
    else:
        assert send(bench, (cmd, sent + 1))[0] == [OK]
    assert bench.ctl.engaged


def test_starting_again_with_the_stick_off_centre_takes_centring_it_first(bench):
    start(bench, "wheel")
    rest = Stick(0.1)
    cancel(bench, stick=rest)
    for _ in range(50):
        assert send(bench, (ENGAGE, bench.nt_now - 1), stick=rest)[0] == [NO]
    held = bench.nt_now - LOOP_US
    assert send(bench, (ENGAGE, held))[0] == [NO]
    assert send(bench, (ENGAGE, held + 1))[0] == [OK] and bench.ctl.engaged
    cancel(bench, stick=rest)
    bench.loop(stick=rest, engage=True)
    assert bench.ctl.engaged


def test_an_engage_is_still_refused_when_it_is_old(bench):
    start(bench, "wheel")
    bench.run(3.0)
    old = bench.nt_now - MAX_AGE_US - 10_000
    acks, _ = send(bench, (CANCEL, old), (ENGAGE, old + 1))
    assert acks == [OK, NO] and not bench.ctl.engaged


def test_the_checks_every_command_goes_through():
    h = CommandHandler(BOOT, True, FIELD)
    value = [str(BOOT), "7", *CANCEL]
    assert h.check([*value, "1"], []) == [7, Ack.BAD_ARGUMENTS]
    value[1] = "8"
    assert h.check(value, [], 5) == Command(8, "fsd.cancel", (), 5)
    assert h.check(value, []) == [8, NO]
    assert h.check([str(BOOT + 1), "9", *CANCEL], []) == [9, Ack.WRONG_BOOT_ID]
    assert CommandHandler(BOOT).check(value, []) == [8, Ack.UNKNOWN_COMMAND]


def test_the_capability_bit():
    assert c.CAP_FSD_CANCEL == 64 and c.CAPS_ALL == 127 and FSD_CAPS == 119
    assert c.CAP_FUEL == 128 and not (c.CAPS_ALL | FSD_CAPS) & c.CAP_FUEL
    assert not CAPS & c.CAP_FSD_CANCEL


# the app


@pytest.mark.build("box")
@pytest.mark.parametrize("how", STARTS)
def test_in_the_app(b, how):  # noqa: F811
    if how in ("wheel", "errand"):
        b.engage()
    if how != "wheel":
        assert b.send(*(ENGAGE if how == "fsd.engage" else ("fsd.goto", 900, 400))) == [OK]
    b.run(30)
    assert b.engaged and b.send(*CANCEL) == [OK]
    assert not b.engaged and b.drive == Drive.HUMAN
    assert b.fsd == c.FsdValue(ended=Ended.DRIVER_TAKEOVER)
    assert b.m.said[-1][1] == "self-driving OFF: the dashboard switched it off"
    b.run(60)
    assert not b.engaged and b.send(*CANCEL) == [OK] and b.refusals() == []
    assert b.send(*ENGAGE) == [OK] and b.engaged
    assert b.send(*CANCEL) == [OK] and not b.engaged
    b.engage()


@pytest.mark.build("box")
def test_in_the_app_a_replay_and_another_boot_stop_nothing(b):  # noqa: F811
    b.send(*CANCEL)
    b.engage()
    for boot, nonce, result in ((b.m.feed.boot, b.nonce, 1), (b.m.feed.boot + 1, 900, 4)):
        b.cmd.set([str(boot), str(nonce), *CANCEL], ntcore._now())
        b.run()
        assert [list(v.value) for v in b.acks.readQueue()] == [[nonce, result]]
        assert b.engaged
    assert b.send(*CANCEL, 1) == [Ack.BAD_ARGUMENTS] and b.engaged


@pytest.mark.build("box")
def test_in_the_app_one_from_before_the_session_is_refused(b):  # noqa: F811
    old = ntcore._now()
    b.run(3)
    b.engage()
    b.nonce += 1
    b.cmd.set([str(b.m.feed.boot), str(b.nonce), *CANCEL], old)
    b.run()
    assert [list(v.value) for v in b.acks.readQueue()] == [[b.nonce, NO]]
    assert b.engaged and b.refusals() == []


@pytest.mark.build("box")
@pytest.mark.parametrize("when", ["disabled", "AUTO"])
def test_in_the_app_it_leaves_a_disabled_robot_and_auto_alone(make, when):  # noqa: F811
    app = make()
    app.run(5)
    if when == "AUTO":
        app.m.sim.start_match()
        app.run(3)
    drive = app.drive
    assert drive == (Drive.AUTO if when == "AUTO" else Drive.PARKED)
    assert app.send(*CANCEL) == [OK]
    app.run(20)
    assert app.drive == drive and app.fsd == c.START_FSD and app.refusals() == []


@pytest.mark.build("box")
@pytest.mark.parametrize("goal", [False, True])
def test_in_the_app_it_calls_off_the_engage_after_a_reset(waiting, goal):  # noqa: F811
    app = waiting
    if goal:
        assert app.send("fsd.goto", 700, 400) == [OK] and app.engaged
        app.run(30)
    assert app.send(*CANCEL) == [OK] and not app.engaged
    app.m.sim.start_match()
    app.run(10)
    assert not app.engaged and app.send(*ENGAGE) == [OK] and app.engaged


@pytest.mark.build("box")
def test_one_sent_during_that_wait_stops_it_also_when_it_comes_after(waiting):  # noqa: F811
    app, sent = waiting, ntcore._now()
    app.m.sim.start_match()
    app.run(5)
    assert app.engaged
    app.nonce += 1
    app.cmd.set([str(app.m.feed.boot), str(app.nonce), *CANCEL], sent)
    app.run()
    assert [list(v.value) for v in app.acks.readQueue()] == [[app.nonce, OK]] and not app.engaged


@pytest.mark.build("box")
def test_without_self_driving_the_app_does_not_know_it(make):  # noqa: F811
    app = make(fsd=False)
    app.run(3)
    assert app.send(*CANCEL) == [Ack.UNKNOWN_COMMAND]


# the dash sim


@needs_driver
@pytest.mark.parametrize("how", STARTS)
def test_on_the_dash_sim_with_a_stick(how):
    with Rig(seed=3) as r:
        r.loop(5)
        if how in ("wheel", "errand"):
            r.engage()
        if how != "wheel":
            r.send(*(ENGAGE if how == "fsd.engage" else ("fsd.goto", 800, 400)))
            r.loop(8)
        assert r.robot.fsd.engaged
        r.acks()
        stop = r.send(*CANCEL)
        r.loop()
        assert not r.robot.fsd.engaged and r.acks() == [(stop, OK)]
        assert r.robot.fsd.ended == Ended.DRIVER_TAKEOVER and r.robot.drive == Drive.HUMAN
        r.loop(30)
        assert not r.robot.fsd.engaged and r.refusals() == []
        again = r.send(*ENGAGE)
        r.loop(8)
        assert r.robot.fsd.engaged and r.acks() == [(again, OK)]
        r.send(*CANCEL)
        r.loop()
        r.engage()


@needs_driver
@pytest.mark.parametrize("cmd", [ENGAGE, ("fsd.goto", 800, 400)])
def test_the_simulated_driver_gets_the_robot_back(cmd):
    robot, _, run = world_loop(SimWorld("2026", seed=0), "HUMAN:9999")
    out = robot.inst.getStringArrayTopic(c.CMD).publish(
        ntcore.PubSubOptions(sendAll=True, keepDuplicates=True))  # fmt: skip
    seen = []

    def tap(nonce, *cmds):
        for k, (one, sent) in enumerate(cmds):
            out.set([str(robot.boot), str(nonce + k), *map(str, one)], sent)
        run(10)
        seen.append(robot.fsd.engaged)

    run(50)
    tap(1, (cmd, ntcore._now()))
    tap(2, (CANCEL, ntcore._now()))
    run(100)
    seen.append(robot.fsd.engaged)
    now = ntcore._now()
    tap(3, (cmd, now - 2000), (CANCEL, now - 1000))
    now = ntcore._now()
    tap(5, (CANCEL, now - 2000), (cmd, now - 1000))
    out.close()
    robot.close()
    ntcore.NetworkTableInstance.destroy(robot.inst)
    assert seen == [True, False, False, False, True]


@needs_driver
def test_without_the_fsd_caps_the_dash_sim_does_not_know_it():
    with Rig(seed=3, fsd_caps=False) as r:
        nonce = r.send(*CANCEL)
        r.loop(2)
        assert r.acks() == [(nonce, Ack.UNKNOWN_COMMAND)]
        assert not r.robot.caps & c.CAP_FSD_CANCEL
