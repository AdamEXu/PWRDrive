from __future__ import annotations

import copy
import math

import mujoco
import numpy as np
import pytest

from pwrdrive.config.models import Alliance, Config, FuelConfig, MechanismConfig, RobotEntry
from pwrdrive.core.fuel import FuelState
from pwrdrive.core.sim import WRIST_CMD_BOTTOM, WRIST_CMD_TOP, Controls, Sim

pytestmark = [
    pytest.mark.filterwarnings("ignore:.*ALLIANCE ZONE"),
    pytest.mark.build("box"),
]

BLUE, RED = Alliance.BLUE, Alliance.RED
UP = math.pi / 2
STILL = (0.0, 0.0, 0.0)
MASS = 57.0


def _sim(*poses, alliances=None, seed=0, **fuel) -> Sim:
    pool = {"pool_size": 0, "depot_count": 0, "chute_count": 0, "preload": 0} | fuel
    robots = tuple(
        RobotEntry(name=f"r{i}", start_pose=pose, alliance=alliances[i] if alliances else BLUE)
        for i, pose in enumerate(poses)
    )
    calm = MechanismConfig(jam_intake_rate=0.0, jam_end_rate=0.0, jam_shover_rate=0.0)
    sim = Sim(Config(seed=seed, robots=robots, fuel=FuelConfig(**pool), mechanism=calm))
    sim.reset(seed)
    return sim


class Hits:
    """Drives the robots and notes each INTAKE_IMPACT: who, by whom, how fast, and the robots'
    own velocities in the tick before."""

    def __init__(self, sim: Sim, up=()):
        self.sim, self.seen, self.damage, self.touching = sim, [], [], []
        n = sim.config.num_robots
        self.wrist = [WRIST_CMD_TOP if i in up else WRIST_CMD_BOTTOM for i in range(n)]
        if up:
            self.drive(*[STILL] * n, ticks=150)
            self.damage, self.touching = [], []

    def drive(self, *chassis, ticks: int):
        c = Controls.zeros(len(chassis))
        c.chassis[:] = chassis
        c.wrist_cmd[:] = self.wrist
        for _ in range(ticks):
            before = self.sim.state()
            s = self.sim.step(c)
            for e in self.sim.last_events:
                if getattr(e, "kind", None) == "INTAKE_IMPACT":
                    assert e.robot == e.data[0]
                    self.seen.append((e.data[0], e.data[1], e.data[2] / MASS, before))
            self.damage.append(s.robot_intake_damage.copy())
            self.touching.append(self._touching())
        return s

    def _touching(self) -> set[str]:
        """What robot 0's intake is pressed against."""
        contact, n, name = self.sim._data.contact, self.sim._data.ncon, self.sim.model.geom
        pairs = zip(contact.geom1[:n], contact.geom2[:n], strict=True)
        names = [{name(int(g)).name for g in pair} for pair in pairs]
        return set().union(*(pair for pair in names if "robot0_intake" in pair)) - {"robot0_intake"}


def _long_contact_is_one_hit_credited_as_it_pushes():
    hits = Hits(_sim((13.2, 6.0, 0.0)))
    s = hits.drive((2.1, 0.0, 0.0), ticks=220)
    wall = {"alliance_wall_red"}
    first = hits.touching.index(wall)
    assert hits.touching[first:] == [wall] * (220 - first) and first < 100, "2 s without a gap"
    assert [h[:2] for h in hits.seen] == [(0, -1)] and int(s.robot_intake_impacts[0]) == 1
    assert hits.seen[0][2] == pytest.approx(2.1, abs=0.03)

    # ((2.105 - 1.2) / 1.65)^2, in the share of 57 kg x 2.85 m/s that the hit brings, 145 N s.
    damage = np.array(hits.damage)[:, 0]
    credit = np.diff(damage[first - 1 :])
    assert np.all(credit[:3] > 0.0), "it comes in over three ticks"
    assert np.all(credit[3:] == 0.0), "leaning on costs nothing more"
    assert damage[-1] == pytest.approx(0.301 * 145 / 162.5, abs=0.01)

    s = hits.drive((-2.0, 0.0, 0.0), ticks=60)
    assert hits.touching[-1] == set()
    s = hits.drive((2.1, 0.0, 0.0), ticks=220)
    assert len(hits.seen) == 2 and int(s.robot_intake_impacts[0]) == 2, "a new contact, a new hit"
    assert float(s.robot_intake_damage[0]) == pytest.approx(0.525, abs=0.02)


def _one_blow_on_two_robots_is_two_hits():
    hits = Hits(_sim((8.27, 2.0, UP), (7.77, 5.0, 0.0), (8.77, 5.0, 0.0)), up=(1, 2))
    s = hits.drive((0.0, 2.4, 0.0), STILL, STILL, ticks=120)
    assert sorted(h[:2] for h in hits.seen) == [(0, 1), (0, 2)]
    assert float(s.robot_intake_damage[0]) == pytest.approx(0.27, abs=0.03), "0.136 each"


def _the_owner_of_the_intake_pays_for_the_speed_of_both():
    for ours, theirs, damage in ((2.4, 0.0, 0.318), (0.0, -2.4, 0.212), (1.2, -1.2, 0.271)):
        hits = Hits(_sim((8.27, 2.0, UP), (8.27, 6.0, 0.0)), up=(1,))
        s = hits.drive((0.0, ours, 0.0), (0.0, theirs, 0.0), ticks=150)
        assert len(hits.seen) == 1
        victim, aggressor, closing, before = hits.seen[0]
        assert before.robot_vel[:, 1] == pytest.approx([ours, theirs], abs=0.03)
        assert (victim, aggressor) == (0, 1), "the robot whose intake it is, whoever drove"
        assert closing == pytest.approx(2.42, abs=0.03)
        assert s.robot_intake_damage == pytest.approx([damage, 0.0], abs=0.01)
        assert s.robot_intake_impacts.tolist() == [1, 0]

    hits = Hits(_sim((8.27, 1.5, UP), (8.27, 2.9, 0.0)), up=(1,))
    s = hits.drive((0.0, 3.0, 0.0), (0.0, 2.4, 0.0), ticks=70)
    met = hits.touching.index({"robot1_box"})
    assert met > 20, "they must be up to speed"
    assert not hits.seen and not s.robot_intake_damage.any(), "both fast, closing at 0.6 m/s"

    hits = Hits(_sim((8.27, 2.0, UP), (8.27, 6.0, -UP)))
    s = hits.drive((0.0, 1.2, 0.0), (0.0, -1.2, 0.0), ticks=170)
    assert sorted(h[:2] for h in hits.seen) == [(0, 1), (1, 0)], "roller on roller: both pay"
    assert s.robot_intake_damage == pytest.approx([0.29, 0.29], abs=0.01)


def _a_turning_robot_hits_with_the_speed_of_the_point_that_hits():
    # Robot 1's corner sticks 27 mm into the circle the end of robot 0's roller sweeps. At the
    # corner, 0.65 m out, 6 rad/s is 3.9 m/s, half of it along the normal.
    for turn in (6.0, -6.0):
        hits = Hits(_sim((8.27, 2.0, math.pi), (9.5666, 2.0, math.pi / 4)), up=(1,))
        s = hits.drive((0.0, 0.0, turn), STILL, ticks=40)
        assert [h[:2] for h in hits.seen] == [(0, 1)]
        _, _, closing, before = hits.seen[0]
        assert float(before.robot_vel[0, 5]) == pytest.approx(turn, abs=0.05)
        assert np.abs(before.robot_vel[:, :2]).max() < 0.01, "neither centre moves"
        assert closing == pytest.approx(2.0, abs=0.12)
        assert not s.robot_intake_damage.any(), "about 28 N s, and 34 are free"

    # The same the other way round: robot 1 stands beside a still intake and turns its corner in.
    hits = Hits(_sim((8.27, 2.0, UP), (8.87, 3.10, 0.0)), up=(1,))
    s = hits.drive(STILL, (0.0, 0.0, -4.0), ticks=40)
    assert [h[:2] for h in hits.seen] == [(0, 1)]
    _, _, closing, before = hits.seen[0]
    assert float(before.robot_vel[1, 5]) == pytest.approx(-3.95, abs=0.1)
    assert np.abs(before.robot_vel[:, :2]).max() < 0.01
    assert closing == pytest.approx(1.63, abs=0.12)
    assert not s.robot_intake_damage.any(), "under 34 N s"


@pytest.mark.old_intake
def test_intake_damage_is_per_pair_episode_from_point_velocity_with_incremental_credit():
    """The ledger also says two closing robots split the blame by who moved. They do not: the
    robot whose intake is hit takes all of it, at the closing speed of the two."""
    _long_contact_is_one_hit_credited_as_it_pushes()
    _one_blow_on_two_robots_is_two_hits()
    _the_owner_of_the_intake_pays_for_the_speed_of_both()
    _a_turning_robot_hits_with_the_speed_of_the_point_that_hits()


def _speed_into(sim: Sim, data: mujoco.MjData, geom: str, at, normal) -> float:
    """How fast the point of robot 0 at `at` goes along `normal`, by MuJoCo's own Jacobian."""
    mujoco.mj_forward(sim.model, data)
    jac = np.zeros((3, sim.model.nv))
    body = sim.model.geom(geom).bodyid[0]
    mujoco.mj_jac(sim.model, data, jac, None, np.array(at), body)
    return abs(float(normal @ jac @ data.qvel))


@pytest.mark.old_intake
def test_bump_strike_is_graded_with_the_speed_of_the_point_that_strikes():
    """Coming off the crest, the falling nose whips the arm down, at either heading."""
    for pose, vx in (((2.8, 2.4, 0.0), 2.5), ((13.741, 5.669, math.pi), -2.5)):
        sim = _sim(pose)
        hits, struck = Hits(sim), []
        for _ in range(100):
            before = copy.copy(sim._data)
            known = len(hits.seen)
            hits.drive((vx, 0.0, 0.0), ticks=1)
            if len(hits.seen) > known:
                g1, g2, normal, at, _ = next(iter(sim._tick_hits()))
                assert "robot0_intake" in {sim.model.geom(g).name for g in (g1, g2)}
                struck.append(_speed_into(sim, before, "robot0_intake", at, normal))
        assert hits.seen, "the crossing was no hit"
        _, _, closing, before = hits.seen[-1]
        travelled = abs(float(before.robot_pose[0, 0]) - pose[0])
        assert travelled == pytest.approx(2.011, abs=0.02), "coming off the crest"
        assert abs(float(before.robot_vel[0, 0])) == pytest.approx(2.245, abs=0.03)
        # Sim's lever arm is one physics step old: 9 mm, at 3 rad/s.
        assert closing == pytest.approx(struck[-1], abs=0.04)


def _held(sim: Sim) -> list[list[int]]:
    s = sim.state()
    return [
        np.flatnonzero((s.fuel_state == FuelState.HOPPERED) & (s.fuel_owner == i)).tolist()
        for i in range(sim.config.num_robots)
    ]


def _extake(sim: Sim, who: tuple[int, ...], ticks: int):
    """The EXTAKE events, and the balls that went from a robot to the carpet, tick by tick."""
    told, seen, others = [], [], []
    c = Controls.zeros(sim.config.num_robots)
    c.extake[list(who)] = True
    for _ in range(ticks):
        before, tick = _held(sim), sim.state().tick
        s = sim.step(c)
        for robot, balls in enumerate(before):
            out = [b for b in balls if s.fuel_state[b] == FuelState.IN_PLAY]
            seen += [(tick, robot, b) for b in out]
        for e in sim.last_events:
            if getattr(e, "kind", None) == "EXTAKE":
                assert len(e.data) == 1
                told.append((e.tick, e.robot, e.data[0]))
            else:
                others.append(e)
    return told, seen, others


def test_extake_event_is_emitted():
    sim = _sim((3.0, 2.0, 0.0), (8.27, 4.0, 0.0), pool_size=10, preload=3)
    mine = _held(sim)
    assert [len(balls) for balls in mine] == [3, 3]

    told, seen, others = _extake(sim, (1,), 60)
    assert told == seen, "one event for each ball that came out, at its tick, with its robot"
    assert [robot for _, robot, _ in told] == [1, 1, 1]
    assert sorted(ball for *_, ball in told) == mine[1]
    assert len({tick for tick, *_ in told}) == 3, "one ball at a time"
    assert _held(sim) == [mine[0], []] and not others

    sim.start_match()
    told, seen, others = _extake(sim, (1,), 300)
    kinds = [getattr(e, "kind", None) for e in others]
    assert kinds.count("FIRED") == kinds.count("RECIRC") == 3, "robot 0's balls came back in play"
    assert told == [] and seen == [], "but were shot, and robot 1 is empty"

    sim.reset(0)
    told, seen, _ = _extake(sim, (0, 1), 1)
    assert told == seen and [(tick, robot) for tick, robot, _ in told] == [(0, 0), (0, 1)]


def test_reset_arms_the_shooter_on_preloads_and_rewinds_time_after_settling(monkeypatch):
    poses = (3.0, 2.0, 0.0), (13.5, 6.0, math.pi)
    sim = _sim(*poses, alliances=(BLUE, RED), pool_size=8, preload=3)

    c = Controls.zeros(2)
    c.chassis[:] = [0.0, 1.0, 1.0]
    c.intake_active[:] = True
    for _ in range(200):
        s = sim.step(c)
    assert s.tick == 200 and s.sim_time == pytest.approx(4.0) and sim._data.time > 3.9
    assert s.robot_hopper.tolist() == [0, 0] and abs(float(s.robot_flywheel_sp[0]) - 2280) > 100

    settled_until = []
    step = mujoco.mj_step

    def watched_step(model, data):
        step(model, data)
        settled_until.append(data.time)

    with monkeypatch.context() as m:
        m.setattr(mujoco, "mj_step", watched_step)
        s = sim.reset(0)
    assert max(settled_until) == settled_until[-1] == pytest.approx(0.4, abs=1e-9)
    assert s.tick == 0 and s.sim_time == 0.0 and sim._data.time == 0.0
    assert not s.match.running and s.robot_hopper.tolist() == [3, 3]

    # 135 RPM a metre + 1928, at 2.593 m and 2.405 m from the muzzle to the own HUB.
    assert s.robot_flywheel_sp == pytest.approx([2278.0, 2252.7], abs=1.0)
    for wheels, target in zip(s.robot_flywheel_rpm, s.robot_flywheel_sp, strict=True):
        assert wheels == pytest.approx([target, target]), "at speed at once"
    assert s.robot_spun_up.all()
    # The bearing of the own HUB from each robot's nose.
    assert s.robot_turret == pytest.approx([0.8967, 0.8923], abs=0.002)
    assert s.robot_turret_err == pytest.approx([0.0, 0.0], abs=1e-6)

    s = sim.step(Controls.zeros(2))
    assert s.tick == 1 and s.sim_time == pytest.approx(0.02)
    assert sim._data.time == pytest.approx(0.02)

    empty = _sim(*poses, alliances=(BLUE, RED), pool_size=8, preload=0).state()
    assert empty.robot_flywheel_sp.tolist() == [1500.0, 1500.0], "idle speed without balls"
    assert empty.robot_turret.tolist() == [0.0, 0.0]
