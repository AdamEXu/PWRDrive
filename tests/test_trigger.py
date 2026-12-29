"""Who lets our robot's balls go: self-driving while it drives, else the driver's fire control."""

from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from cli_rig import free_port, run_app
from flightstick_rig import Rig, X
from test_flightstick_app import Session, needs_video

import pwrdrive.app.cli as cli
from pwrdrive.config.models import Config, FuelConfig, MatchConfig, MechanismConfig, RobotEntry
from pwrdrive.control.flightstick import INTAKE, SHOOT, WHEEL
from pwrdrive.control.trigger import Trigger
from pwrdrive.core.match import AUTO_DURATION, PAUSE_DURATION
from pwrdrive.core.sim import Controls
from pwrdrive.dash_sim.contract import Drive
from pwrdrive.render.hud import help_lines

OWNERS = Path(cli.__file__).resolve().parents[2] / "configs" / "battleroom-boxes.toml"


def to_teleop(sim) -> None:
    sim._match_start_tick = sim._tick - round((AUTO_DURATION + PAUSE_DURATION) * 50) + 2


def alone() -> Config:
    clean = {"jam_intake_rate": 0.0, "jam_end_rate": 0.0, "jam_shover_rate": 0.0}
    config = Config(
        fuel=FuelConfig(pool_size=8, depot_count=0, chute_count=0, preload=3),
        match=MatchConfig(practice_drive=False, strict_auto_lockout=True),
        mechanism=MechanismConfig(**clean),
        robots=(RobotEntry(name="ours", alliance="red", control="human", auton="idle"),),
    )
    own = config.our_intake.model_copy(
        update={"jam_rate": 0.0, "jam_rate_abreast": 0.0, "jam_end_rate": 0.0}
    )
    render = config.render.model_copy(update={"meshes": False, "width": 320, "height": 180})
    return config.model_copy(update={"our_intake": own, "render": render})


@needs_video
@pytest.mark.build("box")
@pytest.mark.parametrize("fsd", [False, True])
def test_the_drivers_balls_leave_only_when_told_and_none_stays_inside(monkeypatch, fsd):
    held, messages = [], []

    def feed(s):
        x, y, _, yaw = s.sim._robot_pose4()[0]
        ball = int(np.flatnonzero(s.sim.fuel.state == 0)[0])
        q, d = s.sim.fuel.qpos_slice(ball), s.sim.fuel.dof_slice(ball)
        at = x + 0.60 * np.cos(yaw), y + 0.60 * np.sin(yaw), 0.075
        s.sim._data.qpos[q.start : q.start + 3] = at
        s.sim._data.qvel[d] = 0.0

    with Rig() as rig:
        s = Session(rig)
        s.every.append(lambda s: held.append(int(s.state().robot_hopper[0])))
        publish = cli.ShotFeedback.snapshot

        def snapshot(shots, *a):
            out = publish(shots, *a)
            messages.append(out["shot_msg"])
            return out

        monkeypatch.setattr(cli.ShotFeedback, "snapshot", snapshot)
        s.at(10, lambda s: to_teleop(s.sim))
        s.hold(150, buttons=(SHOOT,))
        s.hold(155)
        s.hold(300, buttons=(INTAKE,))
        s.at(330, feed)
        s.hold(400, buttons=(INTAKE, SHOOT))
        s.at(420, feed)
        s.every.append(lambda s: s.__dict__.update(buttons=()) if s.frame > 420 and any(
            k == "CAPTURE" and f > 420 for f, _, k, _ in s.events) else None)  # fmt: skip
        s.drive(monkeypatch, 620, alone(), auto_start=True, fsd=fsd)

    at = lambda kind: [f for f, _, k, _ in s.events if k == kind]  # noqa: E731
    fired, taken = at("FIRED"), at("CAPTURE")
    assert held[5] == held[145] == 3
    assert messages[140] == "ball ready at the shooter: hold A (stick) to fire"
    assert len([f for f in fired if 150 <= f < 300]) == 3 and max(fired[:3]) > 158
    assert not [f for f in taken if f < 400]
    assert any("hold A (stick) too" in t for t in s.toasts[320])
    assert len(taken) == 1 and len(fired) == 4 and fired[-1] > taken[0] + 5
    assert held[-1] == 0


@needs_video
@pytest.mark.build("box")
def test_the_owners_command_lets_self_driving_decide_when_a_ball_leaves(monkeypatch):
    rig, sims = Rig(red=True), []
    monkeypatch.setattr(cli, "StickReader", lambda _api: SimpleNamespace(start=lambda: rig.reader))
    monkeypatch.setattr(cli, "HidApi", lambda: None)
    fired = {"hand": [0, 0], "self": [0, 0]}
    seen = []

    def script(app):
        def run(n, buttons=(), axes=None, who=None):
            for _ in range(n):
                rig.put(axes, buttons, after_ms=20)
                yield
                for e in app.sim.last_events:
                    if who and getattr(e, "kind", "") == "FIRED":
                        fired[who][e.robot != 0] += 1

        yield from run(3)
        app.press(cli_key("m"))
        yield from run(3)
        sims.append(app.sim)
        to_teleop(app.sim)
        yield from run(200, who="hand")
        switch = app.servers[-1].dash.driver
        assert not switch.engaged and app.states[-1].robot_hopper[0] == 3
        for _ in range(2):
            yield from run(3, (WHEEL,))
            yield from run(4)
        for _ in range(150):
            yield from run(1, who="self")
            seen.append((switch.engaged, app.controls[-1], switch.pilot))
        yield from run(12, axes={X: 1.0})
        seen.append((switch.engaged, app.controls[-1], None))

    argv = ["run", "--config", OWNERS, "--flightstick", "--dash", "--fsd", "--nt-port", free_port(),
            "--strategist", "handwritten", "--others", "0"]  # fmt: skip
    with rig, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        app = run_app(argv, script)
    assert app.code == 0 and sims[0].config.shooting.manual_fire
    assert fired["hand"][0] == 0 < fired["hand"][1]
    *driven, taken_back = seen
    for engaged, c, _ in driven:
        assert engaged and c.hold is None and np.isfinite(c.aim[0]).all()
        assert bool(c.shoot[0]) == bool(c.intake_active[0])
    assert all(c.shoot[1:].all() for _, c, _ in driven)
    assert not taken_back[0] and not taken_back[1].shoot[0] and taken_back[1].hold is not None


def cli_key(name: str) -> int:
    import pygame

    return pygame.key.key_code(name)


def test_what_is_inside_at_a_hand_over_is_shot_and_a_loaded_robot_waits():
    config = alone()
    trigger = Trigger(config, 0)

    def step(base, inside, shoot=False, engaged=False):
        c = Controls.zeros(1)
        c.shoot[0] = shoot
        trigger.apply(c, SimpleNamespace(robot_hopper=[inside]), base, engaged)
        return None if c.hold is None else bool(c.hold[0])

    assert step(Drive.PARKED, 3, shoot=True) is None
    assert step(Drive.AUTO, 3) is None
    assert step(Drive.HUMAN, 3) is True
    assert step(Drive.HUMAN, 3, engaged=True) is None
    assert step(Drive.HUMAN, 2) is False
    assert step(Drive.HUMAN, 0) is True
    assert step(Drive.HUMAN, 1, shoot=True) is False
    trigger.reset()
    assert step(Drive.HUMAN, 3) is True
    with_auton = config.robots[0].model_copy(update={"auton": "scripted:auton_shoot"})
    trigger = Trigger(config.model_copy(update={"robots": (with_auton,)}), 0)
    assert step(Drive.AUTO, 3) is None
    assert step(Drive.HUMAN, 1) is False


def test_the_help_names_the_fire_control():
    keys = dict(help_lines(False, True, "A (stick)"))
    assert "while held" in keys["A (stick)"] and "" not in keys
    assert "" in dict(help_lines(False, True)) and "F" not in dict(help_lines(False))
