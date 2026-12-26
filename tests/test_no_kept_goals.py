"""An `fsd.goto` that finds the robot in the driver's hands is refused, never kept for later."""

import pytest
from stick_rig import Rig
from test_dash_fsd import Bench as GotoBench
from test_dash_fsd import FakePlanner
from test_fsd_drive import b, make  # noqa: F401
from test_late_goals import Wire, call_off, waiting  # noqa: F401

from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.contract import Ack, Drive, Ended, Source, Trip
from pwrdrive.dash_sim.fsd import Stick
from pwrdrive.dash_sim.world import DEFAULT_DRIVER
from pwrdrive.fsd.switch import Rules

needs_driver = pytest.mark.skipif(not DEFAULT_DRIVER.exists(), reason="driver.npz is missing")
GOTO = ("fsd.goto", 600, 400)
REFUSED = (Ack.NOT_ALLOWED, Source.CMD)
PUSHED, RESTING = Stick(0.3), Stick(0.1)


@pytest.fixture(params=["strict", "dash sim", "app"])
def bench(request):
    out = GotoBench(refuses=request.param == "strict")
    if request.param == "app":
        out.ctl = Rules(FakePlanner(), check_driver=False, refuses=False)
    out.run(0.1)
    return out


def refuse(bench, stick):
    step = bench.loop(stick=stick, cmds=[GOTO])
    assert step.acks == [[bench.nonce, Ack.NOT_ALLOWED]] and step.refusals == [REFUSED]
    assert not bench.ctl.engaged


def own_play(bench, stick):
    bench.loop(stick=stick, engage=True)
    assert bench.ctl.engaged and (bench.ctl.trip, bench.ctl.target) == (Trip.NONE, None)


@pytest.mark.parametrize("loops", [0, 20])
@pytest.mark.parametrize("stick", [PUSHED, Stick(r=-0.3), Stick(1.0), Stick(button=True)])
def test_a_goal_while_the_driver_drives_is_refused_and_forgotten(bench, stick, loops):
    for _ in range(loops):
        bench.loop(stick=stick)
    refuse(bench, stick)
    refuse(bench, stick)
    own_play(bench, stick)


@pytest.mark.parametrize("how", ["stick", "cancel"])
def test_a_goal_before_the_stick_is_centred_again_is_refused_and_forgotten(bench, how):
    bench.goto_engaged()
    bench.loop(stick=Stick(1.0) if how == "stick" else RESTING, cancel=how == "cancel")
    assert bench.ctl.ended == Ended.DRIVER_TAKEOVER
    bench.loop(stick=RESTING)
    refuse(bench, RESTING)
    own_play(bench, RESTING)


def test_a_goal_with_the_stick_off_centre_but_no_takeover_engages(bench):
    bench.loop(stick=RESTING)
    step = bench.loop(stick=RESTING, cmds=[GOTO])
    for _ in range(5):
        bench.loop(stick=RESTING)
    assert bench.ctl.engaged and bench.ctl.target.x == 6.0 and step.refusals == []


def test_a_refused_goal_does_not_come_back_when_the_stick_is_centred(bench):
    refuse(bench, PUSHED)
    bench.run(0.5)
    assert not bench.ctl.engaged
    bench.goto_engaged(900, 300)
    assert bench.ctl.target.x == 9.0


def check_a_refusal_and_its_replay(wire, loop):
    wire.nonce += 1
    value = [wire.boot, str(wire.nonce), *map(str, GOTO)]
    wire.cmd.set(value)
    loop()
    (ack,), (refusal,) = wire.ack.readQueue(), wire.refusal.readQueue()
    assert list(ack.value) == [wire.nonce, 1]
    assert bytes(refusal.value) == bytes((1, 1, 1)) and refusal.time == ack.time
    wire.cmd.set(value)
    loop()
    (ack,) = wire.ack.readQueue()
    assert list(ack.value) == [wire.nonce, 1] and wire.refusal.readQueue() == []


@needs_driver
def test_what_the_dash_sim_answers():
    with Rig(seed=3) as r:
        wire = Wire(r.inst, r.robot.boot)
        r.loop(12, y=-0.3)
        check_a_refusal_and_its_replay(wire, lambda: r.loop(y=-0.3))
        r.robot.engage()
        r.loop(y=-0.3)
        assert r.robot.fsd.engaged and r.robot.fsd.trip == Trip.NONE
        wire.close()


@needs_driver
def test_without_the_refusals_bit_the_dash_sim_only_acks():
    with Rig(seed=3) as r:
        r.robot.caps &= ~c.CAP_REFUSALS
        r.loop(12, y=-0.3)
        goto = r.send(*GOTO)
        r.loop(y=-0.3)
        assert r.acks() == [(goto, Ack.NOT_ALLOWED)]
        assert not r.inst.getRawTopic(c.FSD_REFUSAL).exists()


@pytest.mark.build("box")
def test_what_the_app_answers(b):  # noqa: F811
    wire = Wire(b.inst, b.m.feed.boot)
    b.m.stick.axes[1] = -0.3
    b.run(6)
    check_a_refusal_and_its_replay(wire, b.run)
    assert b.m.said[-1][1] == "goal refused: you are driving, centre the stick first"
    b.m.switch.toggle()
    b.run()
    assert b.engaged and b.fsd.trip == Trip.NONE
    wire.close()


@pytest.mark.build("box")
def test_without_the_refusals_bit_the_app_only_acks(b):  # noqa: F811
    b.m.feed.caps &= ~c.CAP_REFUSALS
    b.m.stick.axes[1] = -0.3
    b.run(6)
    assert b.send(*GOTO) == [Ack.NOT_ALLOWED]
    assert not b.inst.getRawTopic(c.FSD_REFUSAL).exists()


@pytest.mark.build("box")
def test_a_goal_from_before_a_reset_of_the_app_is_not_used_after_it(make):  # noqa: F811
    app = make(practice_drive=True)
    app.run(5)
    app.m.stick.axes[1] = -0.3
    app.run(6)
    answer = app.send(*GOTO)
    app.m.reset()
    app.run(2)
    assert app.drive == Drive.HUMAN and not app.engaged
    app.m.switch.toggle()
    app.run()
    assert app.engaged and app.fsd.trip == Trip.NONE
    assert answer == [Ack.NOT_ALLOWED]


@pytest.mark.build("box")
@pytest.mark.parametrize("how", ["key", "wheel"])
def test_a_goal_after_the_wait_was_called_off_with_the_stick_off_centre(waiting, how):  # noqa: F811
    waiting.m.stick.axes[1] = -0.1
    waiting.run(3)
    call_off(waiting, how)
    waiting.run(30)
    assert waiting.send(*GOTO) == [Ack.NOT_ALLOWED]
    assert waiting.refusals() == [(1, *REFUSED)] and not waiting.engaged
    waiting.m.switch.toggle()
    waiting.run()
    assert waiting.engaged and waiting.fsd.trip == Trip.NONE
