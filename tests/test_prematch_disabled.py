"""`match.practice_drive = false`: every robot is disabled until M starts the match. And
`auton = "idle"` under strict lockout: ours stands still through AUTO while the others play."""

from __future__ import annotations

import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pygame
import pytest
from cli_rig import AUTO, PRE, TELEOP, run_app, ticks, until, write_config
from flightstick_rig import Rig, Y
from nt_rig import Client, free_port
from test_dash_feed import Publishers, every
from test_ux_hud import _render

import pwrdrive.app.cli as cli
from pwrdrive.app.cli import _build_auton_sources, _build_sources, _controls_from_sources
from pwrdrive.config import load_config
from pwrdrive.config.models import Config, MatchConfig
from pwrdrive.core.match import FULL_MATCH_DURATION, PAUSE_DURATION, TICK_HZ
from pwrdrive.core.sim import WRIST_CMD_TOP, Controls, Sim
from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.contract import Drive
from pwrdrive.render.hud import HudOverlayState, HudRenderer

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
OWNERS = ("boxes.toml", "battleroom-boxes.toml")
DISABLED = "[match]\npractice_drive = false\nstrict_auto_lockout = true"
US = '[[robots]]\nname = "r0"\nalliance = "blue"\ncontrol = "human"\nauton = "idle"\n'
POST = 3


def everything(n: int) -> Controls:
    """Every robot told to drive, spin, intake, shoot and stow at once."""
    controls = Controls.zeros(n)
    controls.chassis[:] = (3.0, 1.0, 2.0)
    controls.intake_active[:] = controls.shoot[:] = True
    controls.wrist_cmd[:] = WRIST_CMD_TOP
    return controls


def moved(state, since) -> np.ndarray:
    return np.linalg.norm((state.robot_pose - since.robot_pose)[:, :2], axis=1)


def turned(state, since) -> np.ndarray:
    turn = (state.robot_pose - since.robot_pose)[:, 2]
    return np.abs((turn + np.pi) % (2 * np.pi) - np.pi)


def test_the_owners_battleroom_is_the_battleroom_with_all_six_robots_playing():
    want = tomllib.loads((CONFIGS / "battleroom.toml").read_text())
    want["match"] |= {"practice_drive": False, "strict_auto_lockout": True}
    want["render"]["meshes"] = False
    want["robots"][0]["auton"] = "idle"
    want["others"] = {"strength": 0.5}
    assert tomllib.loads((CONFIGS / "battleroom-boxes.toml").read_text()) == want


def test_the_owners_single_robot_is_the_default_one_with_four_settings_changed():
    default, ours = load_config(), load_config(CONFIGS / "boxes.toml")
    match = {"practice_drive": False, "strict_auto_lockout": True}
    assert ours == default.model_copy(
        update={
            "match": default.match.model_copy(update=match),
            "robots": (default.robots[0].model_copy(update={"auton": "idle"}),),
        }
    )
    assert ours.render.meshes is False and default.match.practice_drive is True


@pytest.mark.parametrize("practice", [True, False])
def test_a_recorded_config_names_the_key_only_when_it_is_false(practice):
    config = Config(match=MatchConfig(practice_drive=practice))
    dumped = config.model_dump_json()
    assert ("practice_drive" in dumped) != practice
    assert Config.model_validate_json(dumped) == config


@pytest.mark.build("box")
@pytest.mark.parametrize("name", OWNERS)
def test_before_the_match_nothing_moves_spins_or_fires(name):
    config = load_config(CONFIGS / name)
    sim = Sim(config)
    start = state = sim.reset(config.seed)
    n = config.num_robots
    for _ in range(100):
        state = sim.step(everything(n))
        assert not sim.last_events
    assert moved(state, start).max() < 1e-3 and turned(state, start).max() < 1e-3
    assert not state.robot_flywheel_rpm.any() and not sim.power_state()[1].any()
    assert (state.robot_turret == start.robot_turret).all()
    assert state.robot_intake_down.all(), "the intake was raised"
    assert (state.robot_hopper == start.robot_hopper).all()
    assert not state.robot_last_controls.any()


@pytest.mark.build("box")
def test_a_disabled_robot_that_is_moving_brakes_to_rest():
    sim = Sim(load_config(CONFIGS / "boxes.toml"))
    start = sim.reset(0)
    sim._data.qvel[sim._qvel_adr[0]] = 3.0
    for _ in range(TICK_HZ):
        state = sim.step(everything(1))
    assert 0.2 < moved(state, start)[0] < 0.7
    assert np.linalg.norm(state.robot_vel[0, :2]) < 0.02


@pytest.mark.build("box")
def test_in_auto_ours_stands_still_and_the_others_play():
    config = load_config(CONFIGS / "battleroom-boxes.toml")
    sim = Sim(config)
    launch = state = sim.reset(config.seed)
    sources, autons = _build_sources(config, keyboard=None), _build_auton_sources(config)
    ours_fired, path = 0, np.zeros(config.num_robots)

    def step():
        nonlocal state, ours_fired
        controls = _controls_from_sources(sources, state, config.num_robots, autons)
        controls.chassis[0], controls.intake_active[0], controls.shoot[0] = (-3, 1, 2), True, True
        before, state = state, sim.step(controls)
        path[:] += moved(state, before)
        ours_fired += sum(
            getattr(e, "kind", None) == "FIRED" and e.robot == 0 for e in sim.last_events
        )

    for _ in range(100):
        step()
    assert moved(state, launch).max() < 1e-3
    sim.start_match()
    path[:] = 0.0
    while state.match.match_state != TELEOP:
        step()
        if state.match.match_state == AUTO:
            assert moved(state, launch)[0] < 0.02 and turned(state, launch)[0] < 0.02
    assert ours_fired == 0
    assert state.robot_hopper[0] == launch.robot_hopper[0]
    assert (moved(state, launch)[1:] > 1.0).sum() >= 3
    assert (path[1:] > 1.0).all()
    for _ in range(50):
        step()
    assert moved(state, launch)[0] > 0.3, "the driver has no control in TELEOP"


@pytest.mark.build("box")
def test_the_feed_through_a_whole_match(tmp_path):
    config = load_config(write_config(tmp_path / "c.toml", top=DISABLED, robots=US))
    sim = Sim(config)
    sim.reset(0)
    seen = {}
    with Publishers(sim) as p:

        def run(n):
            for _ in range(n):
                state = sim.step(Controls.zeros(1))
                p.feed.publish(state, [False])
                p.now += 20_000
                for _, v in p.sent(c.STATE)[0]:
                    seen.setdefault(int(state.match.match_state), []).append(c.unpack_state(v)[0])

        run(20)
        sim.start_match()
        run(round((FULL_MATCH_DURATION + PAUSE_DURATION) * TICK_HZ) + 20)
    assert seen == {
        PRE: [Drive.PARKED], AUTO: [Drive.AUTO], TELEOP: [Drive.HUMAN], POST: [Drive.PARKED]
    }  # fmt: skip


def app(tmp_path, *flags, script, match=DISABLED):
    config = write_config(tmp_path / "c.toml", top=match, render="meshes = false", robots=US)
    return run_app(["run", "--config", config, *flags], script)


@pytest.mark.build("box")
def test_keys_m_and_r_in_the_app(tmp_path):
    port, marks = free_port(), {}

    def script(app):
        now = lambda: len(app.states) - 1  # noqa: E731
        app.keys.hold(pygame.K_w, pygame.K_q, pygame.K_SPACE)
        yield from ticks(60)
        app.press(pygame.K_r)
        yield from ticks(60)
        marks["prematch"] = now()
        app.press(pygame.K_m)
        yield from ticks(100)
        marks["elapsed"] = app.states[-1].match.elapsed
        app.press(pygame.K_m)
        yield from ticks(100)
        marks["twice"] = app.states[-1].match.elapsed
        yield from until(lambda: app.states[-1].match.match_state == TELEOP, "TELEOP")
        marks["auto"] = now()
        yield from ticks(50)
        marks["teleop"] = now()
        app.press(pygame.K_r)
        yield from ticks(100)
        marks["reset"] = now()
        app.press(pygame.K_m)
        yield from ticks(20)

    run = app(tmp_path, "--nt-port", port, script=script)
    assert run.code == 0
    states, start = run.states, run.states[0]
    assert any(k.chassis.any() for k in run.controls[: marks["prematch"]]), "no key was read"
    assert max(moved(s, start)[0] for s in states[: marks["auto"]]) < 1e-3
    assert marks["twice"] == pytest.approx(marks["elapsed"] + 2.0, abs=0.05)
    assert moved(states[marks["teleop"]], start)[0] > 0.3
    after = states[marks["teleop"] + 3 : marks["reset"]]
    assert {int(s.match.match_state) for s in after} == {PRE}
    assert max(moved(s, start)[0] for s in after) < 1e-3
    assert not any(s.robot_flywheel_rpm.any() for s in after)
    assert states[-1].match.match_state == AUTO


@pytest.mark.build("box")
@pytest.mark.parametrize(
    ("flags", "drive"), [((), Drive.PARKED), (("--practice",), Drive.HUMAN)]
)
def test_practice_restores_free_driving(tmp_path, flags, drive):
    port, seen = free_port(), []

    def script(app):
        client = Client(port)
        sub = every(client.inst, c.STATE)
        app.keys.hold(pygame.K_w)
        try:
            yield from until(lambda: sub.get() != b"", "/dash/state", seconds=30)
            yield from ticks(60)
            seen.append(c.unpack_state(sub.get())[0])
        finally:
            sub.close()
            client.close()

    run = app(tmp_path, "--dash", "--nt-port", port, *flags, script=script)
    assert run.code == 0 and seen == [drive]
    assert {int(s.match.match_state) for s in run.states} == {PRE}
    far = moved(run.states[-1], run.states[0])[0]
    assert far > 0.5 if flags else far < 1e-3
    assert run.states[-1].robot_flywheel_rpm.all() == bool(flags)


@pytest.mark.build("box")
def test_the_flightstick_missing_plugged_in_and_unplugged(tmp_path, monkeypatch):
    rig = Rig()
    monkeypatch.setattr(cli, "StickReader", lambda _api: SimpleNamespace(start=lambda: rig.reader))
    asked = []

    def script(app):
        app.keys.hold(pygame.K_w)
        yield from ticks(40)
        asked.append(bool(app.controls[-1].chassis.any()))
        for _ in range(40):
            rig.put({Y: -1.0}, after_ms=20)
            yield
        asked.append(bool(app.controls[-1].chassis.any()))
        rig.bus.plugged = False
        rig.lose()
        for _ in range(40):
            rig.advance(20)
            yield
        asked.append(bool(app.controls[-1].chassis.any()))

    run = app(tmp_path, "--flightstick", script=script)
    assert run.code == 0 and asked == [True, True, False]
    assert max(moved(s, run.states[0])[0] for s in run.states) < 1e-3


@pytest.mark.parametrize("practice", [True, False])
def test_the_hud_says_whether_the_robot_can_drive(monkeypatch, practice):
    said = []
    draw = HudRenderer._blit_text
    monkeypatch.setattr(
        HudRenderer, "_blit_text", lambda s, surf, text, *a, **k: said.append(text)
        or draw(s, surf, text, *a, **k)
    )  # fmt: skip
    overlay = HudOverlayState(practice_drive=practice, help_visible=True)
    _render(HudRenderer(), 0, overlay=overlay)
    text = " ".join(said)
    assert "PRESS  M  TO START MATCH" in text
    assert ("free drive until then" in text) == practice
    assert ("free-drive until you press it" in text) == practice
    assert ("ROBOT DISABLED" in text) != practice
    assert ("disabled until you press it" in text) != practice
