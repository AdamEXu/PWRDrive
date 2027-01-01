"""Shots and passes from a moving robot get where they are meant to go, or `aiming.shot` says no."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from pwrdrive.config.models import Config
from pwrdrive.core import aiming, ballistics, strikes
from pwrdrive.core.intake import FireRequest
from pwrdrive.core.sim import Sim
from pwrdrive.workers import WorkerPool

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "sim"))
import shoot_on_the_move as measure  # noqa: E402

CONFIG = Config()
CORRECTED = Config(field_file=CONFIG.field_file.with_name("rebuilt_2026_v2.toml"))
HUB = (4.6256, 4.0345, CONFIG.shooting.hub_opening_z)
RADIUS = CONFIG.fuel.diameter / 2.0


@pytest.fixture(scope="module")
def rig():
    return measure.Rig()


def ask(r, toward=0.0, across=0.0, turn=0.0, target=HUB):
    pose = (target[0] - r, target[1], 0.25, 0.0)
    return aiming.shot(CONFIG, pose, (toward, across, turn), target)


def launch(shot, pose, vel, target):
    """Where and how a ball in the air for `shot.flight` leaves, the way the turret points."""
    sc, sh = CONFIG.launch(0), CONFIG.shooter
    x, y, z, yaw = pose
    lag = sh.track_tau * vel[2]
    azimuth = yaw + shot.turret + lag
    ox, oy, oz = sc.turret_offset
    p = np.array((
        x + math.cos(yaw) * ox - math.sin(yaw) * oy + sc.muzzle_radius * math.cos(azimuth),
        y + math.sin(yaw) * ox + math.cos(yaw) * oy + sc.muzzle_radius * math.sin(azimuth),
        z + oz,
    ))  # fmt: skip
    t = shot.flight
    climb = (target[2] - p[2] + 0.5 * ballistics.G * t * t) / t
    v = ballistics.launch_velocity(azimuth, climb / math.sin(ballistics.LAUNCH_ELEVATION))
    return p, v + (*vel[:2], 0.0)


def lands(shot, pose, vel, target):
    p, v = launch(shot, pose, vel, target)
    return p[:2] + v[:2] * shot.flight


@pytest.mark.parametrize("target", (HUB, (1.5, 6.0, RADIUS)), ids=("hub", "pass"))
def test_the_aim_brings_the_ball_down_on_the_target_whatever_the_robot_does(target):
    rng = np.random.default_rng(0)
    for _ in range(300):
        r, a = rng.uniform(4.0, 6.0), rng.uniform(-math.pi, math.pi)
        pose = (target[0] + r * math.cos(a), target[1] + r * math.sin(a), 0.25, rng.uniform(-3, 3))
        vel = (*rng.uniform(-1.0, 1.0, 2), rng.uniform(-2.0, 2.0))
        shot = aiming.shot(CONFIG, pose, vel, target)
        if shot.miss > 1e-3:
            continue
        # `lands` leaves out what passing by the target adds to the turret's lead.
        assert np.hypot(*(lands(shot, pose, vel, target) - target[:2])) < 0.12


def test_what_cannot_be_reached_is_said_and_why():
    assert ask(3.0).ok and ask(3.0).why == ""
    assert ask(1.0).why == aiming.TOO_CLOSE
    assert ask(8.8).why == aiming.TOO_FAR
    assert ask(2.0, toward=2.0).why == aiming.TOO_CLOSE and ask(2.0).ok
    assert ask(5.5, toward=-2.5).why == aiming.TOO_FAR and ask(5.5).ok
    assert ask(3.0, turn=3.0).why == aiming.TURNING and ask(3.0, turn=2.0).ok
    assert ask(1.2, toward=-3.5).why == aiming.WHEELS
    floor = (1.0, 4.0, RADIUS)
    assert ask(2.5, target=floor).why == aiming.TOO_CLOSE and ask(6.0, target=floor).ok


@pytest.mark.parametrize(
    ("r", "speed", "way"),
    ((2.9, 1.5, "towards"), (4.0, 3.0, "towards"), (2.5, 3.0, "across"), (3.0, 2.0, "away")),
)
def test_shots_from_a_driving_robot_go_in(rig, r, speed, way):
    rows = [measure.trial(rig, k, r, speed, measure.WAYS[way], 0.0, None)[0] for k in range(6)]
    assert all(row["says"] and row["into"] for row in rows)


def test_standing_and_turning_shots_go_in(rig):
    for k, (r, turn) in enumerate(((1.6, 0.0), (3.0, 0.0), (6.0, 0.0), (3.0, 2.0), (5.0, 2.5))):
        (row,) = measure.trial(rig, k, r, 0.0, 0.0, turn, None)
        assert row["into"], (r, turn, row)


@pytest.mark.parametrize("way", measure.WAYS)
def test_passes_from_a_driving_robot_come_down_on_the_point(rig, way):
    for k in range(4):
        r = 4.5 if way == "away" else 6.5
        (row,) = measure.trial(rig, k, r, 2.0, measure.WAYS[way], 0.0, True)
        # The robot lets go once the turret is within `aim_tolerance`, so a ball that comes through
        # while it still swings round may be that far to the side.
        side = 0.05 + rig.sim.config.shooter.aim_tolerance * row["range"]
        assert row["says"] and abs(row["long"]) < 0.15 and abs(row["left"]) < side, row


def test_the_wheels_make_up_for_trailing_a_robot_that_drives_away(rig):
    (row,) = measure.trial(rig, 0, 3.0, 2.5, measure.WAYS["away"], 0.0, None)
    assert row["into"] and abs(row["long"]) < 0.05


def test_a_robot_given_a_point_holds_its_ball_until_told_to_shoot(rig):
    rig.start(0, (2.0, 2.0, 0.0), (0.0, 0.0, 0.0))
    rig.give(0)
    sim, aim = rig.sim, np.array([[8.0, 2.0]])
    ready = [FireRequest(robot=0, ball=0)]
    for tick in range(60):
        told = np.array([tick >= 50])
        sim.shooting.tick(sim._data, tick, sim._robot_pose4(), ready if tick >= 40 else [], told,
                          sim._fsm, sim._rng_shooting, aim=aim)  # fmt: skip
        assert bool(sim.fuel.hoppers[0]) == (tick < 50)


def test_the_aim_goes_by_what_the_robot_measures_not_by_what_it_does(rig):
    rig.start(0, (2.0, 4.0, 0.0), (0.0, 0.0, 0.0))
    s = rig.sim.shooting
    pose = rig.sim._robot_pose4()
    still, moving = (np.array([[0.0, v, 0.0]]) for v in (0.0, 1.0))
    args = (rig.sim._data, 0, pose, [], np.zeros(1, bool), rig.sim._fsm, rig.sim._rng_shooting)
    s._fuel.hoppers[0].append(0)
    s.tick(*args, vel=moving[:, :2], seen=still)
    held = float(s.shooter.turret_target[0])
    s.tick(*args, vel=still[:, :2], seen=moving)
    led = float(s.shooter.turret_target[0])
    assert held == pytest.approx(aiming.shot(CONFIG, pose[0], still[0], HUB).turret)
    assert led == pytest.approx(aiming.shot(CONFIG, pose[0], moving[0], HUB).turret)
    assert led < held - 0.2


def test_a_shot_that_would_meet_the_front_edge_of_the_hub_is_too_close():
    pose = (HUB[0] - 1.8, HUB[1], 0.25, 0.0)
    assert aiming.shot(CORRECTED, pose, (0.0, 0.0, 0.0), HUB).why == aiming.TOO_CLOSE
    assert ask(1.8).ok


def test_what_it_says_yes_to_meets_nothing_before_the_opening():
    parts = strikes.parts(Sim(CORRECTED).model, 0.5)
    rng, yes = np.random.default_rng(2), 0
    for _ in range(600):
        pose = (*rng.uniform((1.6, 1.8), (3.5, 6.3)), 0.25, rng.uniform(-3, 3))
        vel = (*rng.uniform(-3.0, 3.0, 2), 0.0)
        shot = aiming.shot(CORRECTED, pose, vel, HUB)
        if not shot.ok:
            continue
        p, v = launch(shot, pose, vel, HUB)
        met = strikes.arc_strike(parts, *p, *v, RADIUS, strikes.LIDS["blue"], 0.02, 0.6)
        assert not 0.0 <= met < shot.flight - 1e-6, (pose, vel)
        yes += 1
    assert yes > 200


@pytest.mark.parametrize("config", (CONFIG, CORRECTED), ids=("old", "corrected"))
@pytest.mark.parametrize("z", [0.5, 1.2, 1.4, 2.5])
def test_a_robot_thrown_above_the_opening_still_gets_an_aim(z, config):
    shot = aiming.shot(config, (HUB[0] - 2.5, HUB[1], z, 0.0), (3.0, 0.0, 1.0), HUB)
    assert np.isfinite([shot.turret, shot.distance, shot.rpm, shot.miss, shot.flight]).all()


def test_another_checkout_is_measured_in_a_pool(tmp_path):
    (tmp_path / "pwrdrive").mkdir()
    (tmp_path / "pwrdrive" / "__init__.py").touch()
    (tmp_path / "pwrdrive" / "here.py").touch()
    with WorkerPool(1, "spawn") as pool:
        for _ in range(2):
            pool.submit(measure.use_checkout, str(tmp_path)).result()
            used = pool.submit(eval, "__import__('pwrdrive.here').here.__file__").result()
            assert used == str(tmp_path / "pwrdrive" / "here.py")
