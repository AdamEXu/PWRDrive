"""Our robot launches at its hub from its own zone only (G407), whoever drives it and however it was
taken over; from anywhere else what is inside goes to our side or waits."""

from __future__ import annotations

import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from cli_rig import free_port, run_app
from flightstick_rig import TWIST, Rig, X
from test_trigger import OWNERS, alone, cli_key, to_teleop

import pwrdrive.app.cli as cli
from pwrdrive.config.models import ShootingConfig
from pwrdrive.control.flightstick import WHEEL
from pwrdrive.core import ballistics
from pwrdrive.core.sim import Controls, Sim

HALF = 0.4572
pytestmark = pytest.mark.build("box")


class Referee:
    """Judges every launch of robot 0 by the ball's arc and the bumpers, not by the sim's flags."""

    def __init__(self, sim):
        self.sim = sim
        self.red = sim.robot_alliance_names[0] == "red"
        self.field = sim._field
        self.name = "red" if self.red else "blue"
        self.passed = self.scored = self.illegal = 0

    def nearest(self, pose) -> float:
        reach = HALF * (abs(math.cos(pose[2])) + abs(math.sin(pose[2])))
        depth = self.field.length - pose[0] if self.red else pose[0]
        return depth - reach

    def watch(self, state) -> None:
        for e in self.sim.last_events:
            if getattr(e, "kind", "") != "FIRED" or e.robot != 0:
                continue
            f = next(f for f in self.sim.shooting.pending_flights() if f.ball == e.data[0])
            hub = self.field.hub_opening_center(self.name, self.sim.config.shooting.hub_opening_z)
            t = ballistics.descent_time(f.p0[2], f.v0[2], hub[2])
            at_hub = t is not None and np.hypot(*(f.p0 + f.v0 * t)[:2] - hub[:2]) < 1.2
            home = self.nearest(state.robot_pose[0]) <= 4.0033
            self.scored += at_hub and home
            self.illegal += at_hub and not home
            self.passed += not at_hub


def put(sim, depth: float, y: float, yaw: float = 0.0, vx: float = 0.0) -> None:
    red = sim.robot_alliance_names[0] == "red"
    q, v = sim._qpos_adr[0], sim._qvel_adr[0]
    x = sim._field.length - depth if red else depth
    sim._data.qpos[q : q + 3] = x, y, sim._home_qpos[q + 2]
    sim._data.qpos[q + 3 : q + 7] = math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)
    sim._data.qvel[v : v + 6] = -vx if red else vx, 0.0, 0.0, 0.0, 0.0, 0.0


@pytest.mark.parametrize("way", ["stick", "twist", "trim wheel", "T"])
def test_a_takeover_outside_our_zone_never_shoots_at_our_hub(monkeypatch, way):
    rig, said, seen = Rig(red=True), [], {}
    monkeypatch.setattr(cli, "StickReader", lambda _api: SimpleNamespace(start=lambda: rig.reader))
    monkeypatch.setattr(cli, "HidApi", lambda: None)
    snapshot = cli.ShotFeedback.snapshot

    def spy(shots, *a):
        out = snapshot(shots, *a)
        said.append(out["shot_msg"])
        return out

    monkeypatch.setattr(cli.ShotFeedback, "snapshot", spy)

    def script(app):
        def run(n, buttons=(), axes=None):
            for _ in range(n):
                rig.put(axes, buttons, after_ms=20)
                yield
                if "referee" in seen:
                    seen["referee"].watch(app.states[-1])

        yield from run(3)
        app.press(cli_key("m"))
        yield from run(3)
        to_teleop(app.sim)
        yield from run(5)
        put(app.sim, 8.0, 2.4)
        yield from run(3)
        app.press(cli_key("t"))
        yield from run(2)
        switch = app.servers[-1].dash.driver
        seen["engaged"], seen["inside"] = switch.engaged, int(app.states[-1].robot_hopper[0])
        seen["referee"] = Referee(app.sim)
        if way == "stick":
            yield from run(12, axes={X: 0.5})
        elif way == "twist":
            yield from run(12, axes={TWIST: 0.8})
        elif way == "trim wheel":
            yield from run(4, (WHEEL,))
        else:
            app.press(cli_key("t"))
        yield from run(1)
        seen["off"] = not switch.engaged
        yield from run(150)
        seen["left"] = int(app.states[-1].robot_hopper[0])

    argv = ["run", "--config", OWNERS, "--flightstick", "--dash", "--fsd",
            "--strategist", "handwritten", "--nt-port", free_port()]  # fmt: skip
    with rig, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        app = run_app(argv, script)
    assert app.code == 0 and seen["engaged"] and seen["off"] and seen["inside"] >= 2
    ref = seen["referee"]
    assert ref.illegal == 0 and ref.passed >= 2 and seen["left"] == 0
    assert any(s and s.startswith("PASSING to our side") for s in said)


def by_hand(**shooting) -> Sim:
    config = alone()
    rules = ShootingConfig(**({"manual_fire": True, "legal_robot": 0} | shooting))
    sim = Sim(config.model_copy(update={"shooting": rules}))
    sim.reset(0)
    sim.start_match()
    to_teleop(sim)
    sim.step(Controls.zeros(1))
    sim.step(Controls.zeros(1))
    return sim


def fire(sim, ticks: int, vx: float = 0.0, omega: float = 0.0, each=None) -> Referee:
    ref, c = Referee(sim), Controls.zeros(1)
    c.shoot[0] = True
    c.chassis[0] = -vx if ref.red else vx, 0.0, omega
    for _ in range(ticks):
        state = sim.step(c)
        ref.watch(state)
        if each is not None:
            each(state)
    return ref


def test_the_place_says_where_a_held_trigger_sends_the_balls():
    sim = by_hand()
    put(sim, 2.5, 2.4)
    ref = fire(sim, 120)
    assert (ref.scored, ref.passed, ref.illegal) == (3, 0, 0) and sim.shooting.aiming.home
    sim = by_hand()
    put(sim, 7.5, 2.4)
    ref = fire(sim, 120)
    assert (ref.scored, ref.passed, ref.illegal) == (0, 3, 0) and not sim.shooting.aiming.home


def test_without_the_rule_the_same_balls_are_illegal_and_with_it_the_foul_would_be_counted():
    sim = by_hand(legal_robot=None)
    put(sim, 5.75, 1.0)
    assert fire(sim, 120).illegal == 3

    sim = by_hand()
    put(sim, 5.75, 1.0)
    sim.shooting._strays = lambda *_a: False
    sim.shooting._aim_legally = lambda *_a: None
    fouls = []
    ref = fire(sim, 120, each=lambda _s: fouls.extend(
        e for e in sim.last_events if getattr(e, "kind", "") == "FOUL_G407"))  # fmt: skip
    assert ref.illegal == 3 == len(fouls)
    assert int(sim.state().match.foul_points[1]) == 45


def test_no_pass_behind_the_hub_or_under_the_trench_holds_the_balls_until_there_is_one():
    for y, why in ((4.0, "hub"), (0.6387, "roof")):
        sim = by_hand()
        put(sim, 6.5 if why == "hub" else 4.6, y)
        ref = fire(sim, 80)
        assert ref.scored + ref.passed + ref.illegal == 0
        assert sim.shooting.aiming.blocked == why and sim.state().robot_hopper[0] == 3
        put(sim, 8.0, 1.6)
        ref = fire(sim, 120)
        assert (ref.scored, ref.passed, ref.illegal) == (0, 3, 0)
        assert sim.state().robot_hopper[0] == 0


@pytest.mark.parametrize("out", [True, False])
@pytest.mark.parametrize("omega", [0.0, 3.0])
def test_crossing_the_line_at_speed_with_the_trigger_held(out, omega):
    launches = 0
    for start in np.arange(2.6, 3.6, 0.2) if out else np.arange(5.4, 6.6, 0.25):
        sim = by_hand()
        put(sim, start, 2.4, vx=3.5 if out else -3.5)
        ref = fire(sim, 60, vx=3.5 if out else -3.5, omega=omega)
        assert ref.illegal == 0
        launches += ref.scored + ref.passed
    assert launches >= 6


def test_a_waiting_ball_stays_in_while_the_wheels_are_too_slow_to_throw_it_out():
    sim = by_hand()
    put(sim, 7.5, 2.4)
    ref = Referee(sim)
    while not ref.passed:
        ref.passed += fire(sim, 1).passed
    wait = Controls.zeros(1)
    wait.hold = np.array([True])
    for _ in range(40):
        sim.step(wait)
    sim.shooting.shooter.spin_down()
    ref = fire(sim, 3)
    assert ref.passed == 0 and sim.shooting.aiming.held == "stray"
    ref = fire(sim, 200)
    assert (ref.scored, ref.passed, ref.illegal) == (0, 2, 0)


def test_an_aim_at_the_hub_is_no_way_round_the_rule():
    sim = by_hand()
    put(sim, 7.5, 2.4)
    c = Controls.zeros(1)
    c.shoot[0], c.hold = True, None
    c.aim = np.array([sim._field.hub("red")["center"][:2]])
    ref = Referee(sim)
    for _ in range(100):
        ref.watch(sim.step(c))
    assert ref.illegal + ref.passed == 0 and sim.state().robot_hopper[0] == 3


def test_the_line_says_what_the_shooter_does_and_why():
    from pwrdrive.app.shooter_line import ShooterLine

    def told(depth, y, pulled=True, ticks=40):
        sim = by_hand()
        put(sim, depth, y)
        line, out = ShooterLine(sim, 0), []
        fire(sim, ticks, each=lambda s: out.append(line.line(s, pulled, True)))
        return out

    assert "SCORING in our hub" in told(2.5, 2.4)
    assert any(t.startswith("PASSING to our side: outside our zone") for t in told(7.5, 2.4) if t)
    assert told(6.5, 4.0)[-1] == "HOLDING 3 balls: a hub is in the way, drive to the side"
    assert told(6.5, 4.0, pulled=False)[-1].startswith("HOLDING 3 balls")
    assert told(2.5, 2.4, ticks=200)[-1] == "READY TO SCORE in our hub"
    assert told(7.5, 2.4, ticks=200)[-1].startswith("READY TO PASS to our side")


def test_a_missed_shot_does_not_cover_why_the_balls_are_held():
    class Says:
        text = "HOLDING 2 balls: a hub is in the way, drive to the side"

        def reset(self):
            pass

        def line(self, state, pulled, running):
            return self.text

    sim = Sim(alone())
    shots = cli.ShotFeedback(sim._field, sim.robot_alliance_names, [0])
    shots.told = Says()
    state = sim.reset(0)
    missed = SimpleNamespace(kind="MISSED", robot=0, data=(1, 0.6, 0.0))
    shots.consume([missed], state, 0.0)
    shots.tell(state, True, True)
    assert shots.snapshot(0.1, 0)["shot_msg"].startswith("HOLDING")
    Says.text = "PASSING to our side"
    shots.consume([missed], state, 1.0)
    shots.tell(state, True, True)
    assert shots.snapshot(1.1, 0)["shot_msg"].startswith("missed")
    foul = SimpleNamespace(kind="FOUL_G407", robot=0, data=(1,))
    Says.text = "HOLDING 1 ball: a hub is in the way, drive to the side"
    shots.consume([foul], state, 2.0)
    shots.tell(state, True, True)
    assert "G407" in shots.snapshot(2.1, 0)["shot_msg"]
