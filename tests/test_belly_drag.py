"""The drag of a belly that rests on something acts where it touches, in both simulators."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from pwrdrive.config.models import Config, FuelConfig, MatchConfig, RobotEntry, RobotParams
from pwrdrive.core.sim import Controls, Sim

pytestmark = pytest.mark.field("2026_v2")
CREST = (4.6256, 0.16542)
NO_BALLS = FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0)


def _config(**robot) -> Config:
    return Config(
        match=MatchConfig(practice_mode=True),
        fuel=NO_BALLS,
        robots=(RobotEntry(name="a", start_pose=(2.5, 2.5, 0.0)),),
        robot_params=RobotParams(**robot),
    )


def _on_the_crest(config: Config) -> Sim:
    sim = Sim(config)
    sim.reset(0)
    q, v = sim._qpos_adr[0], sim._qvel_adr[0]
    sim._data.qpos[q : q + 7] = CREST[0], 2.5, 0.36, 1.0, 0.0, 0.0, 0.0
    sim._data.qvel[v : v + 6] = 0.0
    mujoco.mj_forward(sim.model, sim._data)
    for _ in range(50):
        sim.step(Controls.zeros(1))
    return sim


def test_the_drag_of_a_robot_on_the_crest_acts_at_the_crest():
    sim = _on_the_crest(_config())
    drive = sim._drivetrain
    assert drive.frame_load_share()[0] > 0.9
    com = sim._data.xipos[drive._body_ids[0]]
    at = com + drive._frame_drag_at[0]
    assert at[0] == pytest.approx(CREST[0], abs=0.01)
    assert at[1] == pytest.approx(2.5, abs=0.02)
    assert at[2] == pytest.approx(CREST[1], abs=0.003)


def test_the_brake_turns_the_robot_about_its_centre_of_mass():
    drive = _on_the_crest(_config())._drivetrain
    drive._frame_drag[:], drive._frame_drag_at[:] = 50.0, [0.1, -0.05, -0.2]
    velocity = np.array([[0.6, 0.8]])
    fx, fy, tx, ty, tz = np.zeros((5, 1))
    drive._add_belly_drag(fx, fy, tx, ty, tz, np.array([500.0]), np.ones(1), velocity,
                          np.zeros(1), 0.004)  # fmt: skip
    force = np.array([fx[0], fy[0], 0.0])
    assert force == pytest.approx([-30.0, -40.0, 0.0])
    assert [tx[0], ty[0], tz[0]] == pytest.approx(np.cross([0.1, -0.05, -0.2], force))


def test_old_recordings_keep_the_drag_at_the_centre_of_mass():
    drive = _on_the_crest(_config(belly_drag_at_contact=False))._drivetrain
    assert drive._frame_drag[0] > 50.0
    assert (drive._frame_drag_at == 0.0).all()


def test_the_2d_match_sim_has_it_in_the_same_place():
    from pwrdrive.sim2d.match import MatchSim

    sim = MatchSim(_config(), 1, 1)
    sim.reset(np.array([[2.5, 2.5, 0.0]]), np.zeros(1, np.uint64), stage=False)
    bots = sim.bots
    bots.pos[0, 0], bots.quat[0, 0] = (CREST[0], 2.5, 0.36), (1.0, 0.0, 0.0, 0.0)
    bots.vel[0, 0] = bots.spin[0, 0] = 0.0
    for _ in range(50):
        sim.step()
    at = sim.bots.seen_z[0, 0] + sim.bots.drag_at[0, 0]
    assert sim.bots.frame_drag[0, 0] == pytest.approx(0.15 * 57 * 9.81, rel=0.1)
    assert at[0] == pytest.approx(CREST[0], abs=0.01)
    assert at[2] == pytest.approx(CREST[1], abs=0.003)
