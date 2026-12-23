"""Self-driving: the path and the stand-off on their own, then the real windowed loop."""

from __future__ import annotations

import math

import numpy as np
import pygame
import pytest
from app_rig import App
from flightstick_rig import Rig as StickRig
from flightstick_rig import X
from test_flightstick_app import Session

from pwrdrive.config import load_config
from pwrdrive.core.sim import Sim
from pwrdrive.fsd.field_map import FieldMap
from pwrdrive.fsd.path import make_path
from pwrdrive.fsd.pilot import OUTLINE, Pilot, _hold_off
from pwrdrive.fsd.rig import CONFIG

WHEEL = 14
NOBODY = np.zeros((0, 4))


@pytest.fixture(scope="module")
def field():
    return FieldMap(Sim(load_config(CONFIG)).model)


def plan(field, pos, vel, goal, beyond):
    cap = lambda p, s, via: np.full(len(p), 3.0)  # noqa: E731
    return make_path(field, pos, vel, goal, beyond, field.distances(*goal),
                     field.distances(*beyond), cap, 0.2)  # fmt: skip


def test_the_path_runs_through_the_goal_without_stopping(field):
    goal = (7.0, 6.3)
    p = plan(field, (5.8, 7.2), (1.5, -0.5), goal, (2.7, 5.6))
    miss = np.hypot(*(p.xy - goal).T)
    assert miss.min() <= 0.25 and miss.argmin() < len(p.xy) - 10
    assert p.v.min() >= 0.6


def test_a_route_out_of_our_zone_takes_a_trench_not_a_bump(field):
    p = plan(field, (2.7, 4.0), (0.0, 0.0), (7.0, 5.0), (7.0, 3.0))
    crossing = p.xy[(p.xy[:, 0] > 4.2) & (p.xy[:, 0] < 5.0)]
    assert len(crossing) and all(field.trench_at(*q, 0.0) for q in crossing)


def test_the_stand_off_stops_the_part_toward_a_wall_and_keeps_the_rest(field):
    vx, vy = _hold_off(field.rects, OUTLINE, 8.0, 0.6, 0.0, 2.0, -2.0, 0.0, NOBODY)
    assert vx == pytest.approx(2.0) and -0.9 < vy <= 0.0


def test_engaging_is_refused_only_when_tipped_or_the_match_is_over():
    config = load_config(CONFIG)
    sim = Sim(config)
    state = sim.reset(0)
    pilot = Pilot(config, FieldMap(sim.model))
    assert pilot.refusal(state) == ""
    state.robot_quat[0] = math.cos(0.5), math.sin(0.5), 0.0, 0.0
    assert "tipped" in pilot.refusal(state)
    state.robot_quat[0] = 1.0, 0.0, 0.0, 0.0
    state.match.match_state = 3
    assert "over" in pilot.refusal(state)


def small():
    config = load_config(CONFIG)
    render = config.render.model_copy(update={"width": 320, "height": 180, "fps": 10})
    return config.model_copy(update={"render": render})


def test_t_toggles_and_driving_takes_over():
    def script(app):
        yield 60
        app.mark("off")
        yield from app.tap(pygame.K_t)
        yield 10
        app.mark("on")
        yield from app.tap(pygame.K_t)
        yield 40
        app.mark("hand")
        app.down(pygame.K_w)
        yield 10
        app.up(pygame.K_w)
        yield 10

    app = App().run(small(), script, fsd=True, auto_start=True)
    paths = [len(t.overlay.fsd_path) > 1 for t in app.ticks]
    speed = np.abs(app.commands()).max(axis=1)
    off, on, hand = (app.marks[k] for k in ("off", "on", "hand"))
    assert all(paths[5:off]) and speed[5:off].min() > 0.0
    assert not any(paths[off + 2 : on]) and speed[off + 2 : on].max() == 0.0
    assert all(paths[on + 2 : hand])
    assert not any(paths[hand + 2 :])
    assert np.allclose(app.commands(hand + 2, hand + 9), (3.5, 0.0, 0.0))
    assert speed[-5:].max() == 0.0


def test_the_wheel_engages_on_two_presses_and_the_stick_takes_over(monkeypatch):
    with StickRig() as rig:
        s = Session(rig)
        for frame in (40, 46):
            s.hold(frame, buttons=(WHEEL,))
            s.hold(frame + 3)
        s.hold(90, {X: 1.0})
        s.hold(100)
        for frame in (130, 136, 170):
            s.hold(frame, buttons=(WHEEL,))
            s.hold(frame + 3)
        shown = []
        s.every.append(lambda _: None)
        from pwrdrive.render.pipeline import RenderPipeline

        publish = RenderPipeline.publish

        def seen(pipeline, state, **k):
            shown.append(k["overlay"].fsd_status is not None)
            return publish(pipeline, state, **k)

        monkeypatch.setattr(RenderPipeline, "publish", seen)
        s.drive(monkeypatch, 200, small(), auto_start=True)
    assert not any(shown[:44]) and all(shown[52:88])
    assert not any(shown[96:130]) and all(shown[142:168]) and not any(shown[176:])
