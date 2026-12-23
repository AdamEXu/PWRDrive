"""Self-driving: the path and the stand-off on their own, then the real windowed loop."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pygame
import pytest
from app_rig import App
from flightstick_rig import Rig as StickRig
from flightstick_rig import X
from test_flightstick_app import Session

from pwrdrive.config import load_config
from pwrdrive.config.models import OthersConfig
from pwrdrive.core.sim import Sim
from pwrdrive.fsd.field_map import FieldMap
from pwrdrive.fsd.goals import Plan
from pwrdrive.fsd.lookahead import OUTLINE, STEPS, candidates, choose, roll
from pwrdrive.fsd.path import _turn_wide, make_path
from pwrdrive.fsd.pilot import Pilot
from pwrdrive.fsd.rig import CONFIG, Rig

WHEEL = 14
NOBODY = np.zeros((0, 5))


@pytest.fixture(scope="module")
def field():
    return FieldMap(Sim(load_config(CONFIG)).model)


def plan(field, pos, vel, goal, beyond):
    cap = lambda p, s, via: np.full(len(p), 3.0)  # noqa: E731
    return make_path(field, pos, vel, goal, beyond, field.distances(*goal),
                     field.distances(*beyond), cap, 0.2, np.zeros((0, 2)))  # fmt: skip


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


def test_how_the_path_swings_round_changes_only_when_the_way_clearly_does():
    came, goal = np.array([1.0, 0.0]), np.zeros(2)

    def swing(cosine, was, room=(1.0, 1.0)):
        way = np.array([cosine, math.sqrt(1.0 - cosine**2)])
        clear = lambda x, y: room[0] if y > 0 else room[1]  # noqa: E731
        return _turn_wide(np.arange(12)[:, None] * 0.1 * way, goal, came, 0.4, clear, was)[1]

    assert [swing(k, None) for k in (-0.24, -0.13)] == [1, 0]
    assert [swing(k, 1) for k in (-0.24, -0.13, 0.0)] == [1, 1, 0]
    assert [swing(k, 0) for k in (-0.24, -0.13, -0.4)] == [0, 0, 1]
    assert [swing(-0.9, was, (0.55, 0.58)) for was in (None, -1, 0)] == [-1, -1, 0]
    assert [swing(-0.9, was, (0.55, 0.45)) for was in (1, -1)] == [1, 1]
    assert swing(-0.9, 1, (0.45, 0.45)) == 0


def test_a_chosen_ball_stays_the_goal_unless_another_is_clearly_better(rig):
    pilot, state = Pilot(rig.sim.config, rig.pilot.field, 0), rig.state
    robots, start = np.zeros((0, 5)), (7.0, 4.0)
    dist = pilot.field.distances(*start)

    def pick(near, far, keep=None):
        pos, fuel = state.fuel_pos.copy(), np.full_like(state.fuel_state, 9)
        pos[:2], fuel[:2] = [(7.0, 4.0 + near, 0.075), (7.0, 4.0 - far, 0.075)], 0
        still = np.zeros_like(state.fuel_vel)
        seen = replace(state, fuel_pos=pos, fuel_state=fuel, fuel_vel=still)
        return pilot.goals.pickup(start, None, seen, robots, dist, Plan.PASS, False, keep=keep)

    up = pick(2.0, 9.0)
    assert up.y == 6.0 and pick(2.0, 1.6).y < 4.0
    assert pick(2.0, 1.6, keep=up).y == 6.0
    up = pick(3.0, 9.0)
    assert pick(3.0, 1.6, keep=up).y < 4.0


def test_a_path_into_a_wall_is_followed_along_it_without_touching(field):
    wheels, vel, still = np.zeros(4), np.zeros(3), np.zeros(3)
    pose, base = np.array([7.0, 1.0, 0.0]), np.array([2.0, -2.0, 0.0])
    want = np.array([(7.0 + 2.0 * t, 1.0 - 2.0 * t, 0.0, -math.pi / 4, round(t * 50) - 1, 0.35)
                     for t in (0.2, 0.32, 0.44)])  # fmt: skip
    cands = candidates(base, still, 3.5)
    best = cands[choose(cands, want, wheels, pose, vel, still, field.near, OUTLINE, NOBODY)]
    end = roll(wheels, pose, vel, still, best, STEPS)[-1]
    assert end[0] > 7.2 and end[1] - 0.457 > 0.05


START = {
    "standing still": (2.4, 4.0, 0.3),
    "on a bump": (4.62, 2.4, 0.7),
    "beside a bump": (5.76, 2.4, 2.0),
    "in a trench mouth, crosswise": (5.5, 7.36, -1.1),
    "against a wall": (8.0, 0.52, 0.0),
    "touching a robot": None,
}


@pytest.fixture(scope="module")
def rig():
    config = load_config(CONFIG).model_copy(update={"others": OthersConfig(strength=0.0)})
    rig = Rig(0, config)
    while int(rig.state.match.match_state) != 2:
        rig.step()
    return rig


@pytest.mark.parametrize("where", START)
def test_engaging_is_accepted_wherever_the_robot_stands_and_it_gets_moving(rig, where):
    rig.pilot.disengage()
    place = START[where]
    if place is None:
        x, y, yaw = (float(v) for v in rig.state.robot_pose[1])
        others = rig.state.robot_pose[2:, :2]
        sides = [s for s in (y - 0.915, y + 0.915) if 0.6 < s < 7.4]
        place = (x, max(sides, key=lambda s: np.hypot(*(others - (x, s)).T).min()), yaw)
    x, y, yaw = place
    rig.place(x, y, yaw, 0.0, 0.0)
    assert rig.pilot.engage(rig.state) == ""
    gone = []
    for _ in range(100):
        rig.step()
        assert rig.pilot.engaged, rig.pilot.why_off
        gone.append(math.hypot(*(rig.state.robot_pose[0, :2] - (x, y))))
    assert max(gone) > 0.3


def test_the_look_ahead_starts_from_the_command_the_drivetrain_acts_on_next(rig):
    rig.pilot.disengage()
    rig.place(2.4, 4.0, 0.3, 0.0, 0.0)
    rig.pilot.engage(rig.state)
    for _ in range(20):
        rig.step()
        waiting = rig.pilot._sent.copy()
        rig.step()
        assert np.allclose(rig.state.robot_last_controls[0], waiting)


def test_turning_right_round_keeps_to_one_side():
    turning, yaw = 0.0, 0.0
    for noise in (0.01, -0.01, 0.02, -0.02):
        headings = np.array([math.pi + noise, math.pi - noise, math.pi])
        Pilot._commit_turn(headings, yaw, turning)
        assert (np.sign(headings) == np.sign(headings[0])).all()
        assert turning == 0.0 or np.sign(headings[0]) == np.sign(turning)
        turning = 3.0 * np.sign(headings[0])


def test_engaging_without_anywhere_to_go_is_accepted_and_holds_still(rig, monkeypatch):
    rig.pilot.disengage()
    rig.place(2.4, 4.0, 0.0, 0.0, 0.0)
    monkeypatch.setattr(rig.pilot, "_pick", lambda *a: None)
    assert rig.pilot.engage(rig.state) == ""
    for _ in range(25):
        d = rig.pilot.drive(rig.state)
        assert rig.pilot.engaged and (d.vx, d.vy, d.omega) == (0.0, 0.0, 0.0)
    monkeypatch.undo()
    d = rig.pilot.drive(rig.state)
    assert rig.pilot.path is not None and math.hypot(d.vx, d.vy) > 0.0


def test_a_ball_too_slow_to_leave_the_robot_is_not_let_go(rig):
    rig.place(6.5, 4.0, 0.0, 0.0, 0.0)
    pilot, state = Pilot(rig.config, rig.pilot.field), rig.state.copy()
    pilot.engage(state)
    state.robot_flywheel_rpm[0] = state.robot_flywheel_sp[0] = 1.0
    state.robot_z[0] = -3.0
    assert not pilot._may_fire(state)


def test_engaging_is_refused_only_when_self_driving_cannot_run():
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
    state.match.match_state = 1
    assert pilot.refusal(state) == ""
    match = config.match.model_copy(update={"strict_auto_lockout": True})
    strict = Pilot(config.model_copy(update={"match": match}), pilot.field)
    assert "AUTO" in strict.refusal(state)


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
        config = small()
        waits = config.match.model_copy(update={"practice_drive": False})
        config = config.model_copy(update={"match": waits})
        s.drive(monkeypatch, 200, config, auto_start=True, fsd=True)
    assert not any(shown[:44]) and all(shown[52:88])
    assert not any(shown[96:130]) and all(shown[142:168]) and not any(shown[176:])
