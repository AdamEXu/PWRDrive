"""Robots and balls at the corrected structures, the same in MuJoCo and in the match 2D sim."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pwrdrive.config.models import Config, RobotEntry
from pwrdrive.control.scripted import ScriptedSource
from pwrdrive.core import strikes
from pwrdrive.core.model import build_model, load_field
from pwrdrive.core.sim import Sim
from pwrdrive.sim2d.match import MatchSim
from pwrdrive.sim2d.simref import Sim2d
from pwrdrive.simref.api import FIELD, FLYING, IN_HUB, WAITING, run
from pwrdrive.simref.behaviours.base import ball, go, scenario
from pwrdrive.simref.drivers import config_of
from pwrdrive.simref.mujoco_sim import MujocoSim
from pwrdrive.simref.scenario import ARM_DOWN, ARM_MID, ARM_UP, AT_MUZZLE, Robot

pytestmark = pytest.mark.field("2026_v2")
HALF = 0.4572
HUB = (4.6256, 4.0345)
R = 0.075  # m, a ball
LOW, HIGH = 0.639, 7.430  # m, the middle of the trench lanes


@pytest.fixture(scope="module")
def both():
    sims = MujocoSim(), Sim2d()
    return lambda s: [run(sim, s) for sim in sims]


def over(rec, robot, balls, tick=-1):
    """Which of these balls are above the robot's bumpers and not beside or inside it."""
    x, y, yaw = rec.pose[tick, robot]
    d = rec.ball_pos[tick, balls] - (x, y, 0.0)
    a = math.cos(yaw) * d[:, 0] + math.sin(yaw) * d[:, 1]
    b = math.cos(yaw) * d[:, 1] - math.sin(yaw) * d[:, 0]
    return (abs(a) < HALF) & (abs(b) < HALF)


@pytest.mark.parametrize("y", (LOW, HIGH))
@pytest.mark.parametrize("arm", (ARM_MID, ARM_UP))
def test_a_robot_drives_through_a_trench_unless_its_intake_is_up(both, y, arm):
    robot = Robot("blue", (3.2, y, math.radians(5)))
    s = scenario(130, [robot], schedule=[go(0, 0, arm=arm), go(40, 0, 2.0, arm=arm)])
    x = [rec.pose[-1, 0, 0] for rec in both(s)]
    assert x[0] == pytest.approx(x[1], abs=0.01)
    # The arm's front is .3 m ahead and the trench's only .08 m from the middle of the base.
    assert x[0] > 5.9 if arm == ARM_MID else 4.1 < x[0] < 4.4


def test_a_robot_fits_between_the_tower_and_the_wall(both):
    robot = Robot("blue", (0.5, 2.4, math.pi / 2))
    s = scenario(190, [robot], schedule=[go(0, 0, 0.0, 1.5, arm=ARM_MID)])
    for rec in both(s):
        assert rec.pose[-1, 0, 1] > 5.0


@pytest.mark.parametrize("arm", (ARM_DOWN, ARM_UP))
@pytest.mark.parametrize("y", (3.7456, 4.1741))
def test_an_upright_stops_a_robot_at_full_speed(both, y, arm):
    robot = Robot("blue", (3.2, y, math.pi))
    s = scenario(120, [robot], schedule=[go(0, 0, arm=arm), go(20, 0, -4.4, arm=arm)])
    for rec in both(s):
        assert rec.pose[:, 0, 0].min() > 1.1048 + HALF - 0.08


@pytest.mark.parametrize(
    "start, face",
    (((3.0, 4.1741, 1.2), 1.1048), ((3.0, 3.3168, 1.2), 1.1048), ((7.2, 4.0345, 2.5), 5.4),
     ((6.6, HIGH, 0.76), 4.67), ((6.6, LOW, 0.76), 4.70)),
    ids=("upright", "other upright", "net", "hinged arm", "fixed arm"),
)  # fmt: skip
def test_nothing_thin_lets_a_fast_ball_through(both, start, face):
    s = scenario(60, [Robot("blue", (8.0, 1.8, 0.0))], balls=[ball(*start, vx=-12.0)])
    for rec in both(s):
        assert rec.ball_pos[:, 0, 0].min() > face


def test_balls_roll_between_the_uprights(both):
    s = scenario(150, [Robot("blue", (8.0, 1.0, 0.0))], balls=[ball(2.0, 3.6, vx=-2.0)])
    for rec in both(s):
        assert rec.ball_pos[:, 0, 0].min() < 0.2


def test_returned_balls_land_on_a_robot_at_the_hub_and_roll_off(both):
    robots = [Robot("blue", (2.4, 4.0345, 0.0)), Robot("red", (5.71, 4.0345, 0.0))]
    s = scenario(520, robots, spare=8, gives=[(t, 0, AT_MUZZLE) for t in range(20, 260, 30)])
    for rec in both(s):
        back = [c for c in rec.changes if (c.was, c.now) == (IN_HUB, FIELD)]
        assert len(back) == 8
        for c in back:
            above = [t for t in range(c.tick, 521) if over(rec, 1, [c.ball], t)[0]]
            assert above and rec.ball_pos[above, c.ball, 2].min() > 0.5
        assert not over(rec, 1, [c.ball for c in back]).any()


def test_the_chute_drops_balls_on_a_robot_below_it(both):
    robot = Robot("blue", (0.5, 0.666, 0.0))
    s = scenario(400, [robot], waiting=(6, 0), schedule=[go(0, 0, arm=ARM_MID)])
    for rec in both(s):
        out = [c for c in rec.changes if (c.was, c.now) == (WAITING, FIELD)]
        assert len(out) == 6
        for c in out:
            assert rec.ball_pos[c.tick : c.tick + 25, c.ball, 2].min() > 0.5


def test_balls_pushed_through_the_floor_opening_go_to_the_human_player(both):
    balls = [ball(0.5, 0.45), ball(0.5, 0.88), ball(0.5, 2.0)]
    s = scenario(150, [Robot("blue", (1.5, 0.666, 0.0))], balls=balls,
                 schedule=[go(0, 0, -1.5, arm=ARM_MID)])  # fmt: skip
    for rec in both(s):
        gone = {c.ball for c in rec.changes if c.now == WAITING}
        assert gone == {0, 1}


def test_a_robot_feels_the_depots_edge(both):
    robot = Robot("blue", (2.0, 5.965, math.pi))
    s = scenario(90, [robot], schedule=[go(0, 0, -1.5, arm=ARM_UP)])
    a, b = (rec.z[:, 0].max() for rec in both(s))
    assert 0.004 < a < 0.03 and a == pytest.approx(b, abs=0.001)


def test_a_lowered_intake_passes_over_the_depots_edge(both):
    robot = Robot("blue", (2.0, 5.965, math.pi))
    s = scenario(200, [robot], schedule=[go(0, 0, -0.6, arm=ARM_DOWN)])
    for rec in both(s):
        assert rec.pose[-1, 0, 0] < 0.8 and rec.damage[-1, 0] < 0.01


@pytest.mark.parametrize("way", ((1, 0), (0, 1), (0, -1)))
def test_the_depots_edge_holds_slow_balls(both, way):
    x, y = 0.3048 + 0.05 * way[0], 5.9649 + 0.2 * way[1]
    for speed, held in ((0.5, True), (1.5, False)):
        b = ball(x, y, vx=speed * way[0], vy=speed * way[1])
        s = scenario(120, [Robot("blue", (8.0, 1.0, 0.0))], balls=[b])
        for rec in both(s):
            bx, by, _ = rec.ball_pos[-1, 0]
            assert bool(bx < 0.61 and 5.50 < by < 6.43) is held


@pytest.mark.parametrize(
    "at, target, end",
    (
        ((2.4, 4.0345), (8.0, 4.03), "net, then in"),
        ((3.3, 3.0), (8.0, 4.03), "side of the net"),
        ((2.8, 4.0345), (4.6256, 4.0345), "front edge"),
        ((2.4, 4.0345), (3.4, 4.03), "slope beside the opening"),
        ((3.55, LOW), (4.6, 5.7), "in, from the side"),
        ((4.6256, LOW), (8.0, 4.03), "the trench above"),
        ((3.0, 1.6), (12.0, 4.03), "over everything"),
    ),
)  # fmt: skip
def test_a_shot_stops_at_what_is_really_there(both, at, target, end):
    s = scenario(220, [Robot("blue", (*at, 0.0))], spare=1, aims=[(0, 0, *target)],
                 gives=[(60, 0, AT_MUZZLE)], schedule=[go(0, 0, shoot=True)])  # fmt: skip
    seen = []
    for rec in both(s):
        gone = [c.tick for c in rec.changes if c.now == FLYING]
        stop = next(c for c in rec.changes if c.was == FLYING)
        went_in = any(c.now == IN_HUB for c in rec.changes)
        assert went_in == (" in" in f" {end}" and "net" in end or end.startswith("in"))
        if end == "the trench above":
            assert stop.tick - gone[0] <= 1
        seen.append((stop.tick, *rec.ball_pos[stop.tick, 0]))
    assert seen[0] == pytest.approx(seen[1], abs=0.01)


@pytest.mark.parametrize("turn", (0.0, 30.0, -30.0))
@pytest.mark.parametrize("away, goes_in", ((1.5, False), (1.75, False), (1.95, False), (2.4, True)))
def test_a_shot_goes_in_over_the_rim_and_not_through_the_front(both, away, turn, goes_in):
    a = math.radians(turn)
    at = HUB[0] - away * math.cos(a), HUB[1] - away * math.sin(a)
    s = scenario(130, [Robot("blue", (*at, a))], spare=1, aims=[(0, 0, *HUB)],
                 gives=[(60, 0, AT_MUZZLE)], schedule=[go(0, 0, shoot=True)])  # fmt: skip
    for rec in both(s):
        assert any(c.now == FLYING for c in rec.changes)
        assert any(c.now == IN_HUB for c in rec.changes) == goes_in


@pytest.mark.parametrize("side", ("blue", "red"))
def test_the_opening_lets_balls_in_from_above_only(side):
    fd = load_field(Config().field_file)
    parts = strikes.parts(build_model(Config()), 0.5)
    x, y, rim = fd.hub_opening_center(side, 1.8288)
    away = -1.0 if side == "blue" else 1.0

    def met(dx, up, u, w):
        start = x + away * dx, y, rim + up
        lid = strikes.LIDS[side]
        return strikes.arc_strike(parts, *start, -away * u, 0.0, w, R, lid, 0.02, 0.6)

    through_the_front, onto_the_edge = met(1.0, -0.4, 3.0, 2.0), met(0.9, 0.0, 3.0, 0.8)
    assert 0.0 <= through_the_front < 0.2 and 0.0 <= onto_the_edge < 0.2
    falls_in = met(0.9, 0.3, 3.0, 0.5)
    t = (0.5 + math.sqrt(0.5**2 + 2 * 9.81 * 0.3)) / 9.81
    assert falls_in < 0.0 or falls_in >= t - 1e-6


@pytest.mark.parametrize("hub", (HUB, (16.541 - HUB[0], HUB[1])), ids=("blue", "red"))
def test_a_ball_nobody_shot_that_falls_into_a_hub_comes_back_and_scores_nothing(both, hub):
    robot = Robot("blue", (8.0, 1.0, 0.0))
    s = scenario(200, [robot], balls=[ball(*hub, 2.4)], match="running")
    for rec in both(s):
        assert [(c.was, c.now) for c in rec.changes] == [(FIELD, IN_HUB), (IN_HUB, FIELD)]
        assert (rec.points[-1] == 0).all() and rec.ball_pos[-1, 0, 2] < 0.2


def test_a_scripted_robot_turns_round_again_after_a_reset():
    line = scenario(1, [Robot("blue", (3.55, 5.6, math.pi), drive="script")])
    config = config_of(line)
    sim = MatchSim(config, 1, 1)
    source, runs = ScriptedSource(config.robot_params, "blue", config.field_file), []
    for _ in range(2):
        sim.reset(np.array([[2.4, 5.6, math.pi]]), 0, stage=False)
        sim.start()
        source.reset()
        runs.append([])
        for _ in range(60):
            sim.scripted(np.ones((1, 1), bool))
            runs[-1].append(sim.command.chassis[0, 0, 2])
            sim.step()
        assert source._turn.omega(2.4, math.pi) != 0.0
        assert source._turn.omega(2.4, 0.0) == 0.0
    assert max(map(abs, runs[0])) > 1.0 and runs[0] == runs[1]


def test_robots_start_with_their_bumpers_over_the_line_and_touch_nothing():
    robots = [RobotEntry(name=f"{a}{k}", alliance=a) for a in ("blue", "red") for k in range(3)]
    sim = Sim(Config(robots=tuple(robots)))
    pose = sim.reset(0).robot_pose
    length = sim._field.length
    for k, (x, _, yaw) in enumerate(pose):
        x = x if k < 3 else length - x
        reach = HALF * (abs(math.cos(yaw)) + abs(math.sin(yaw)))
        assert x - reach < 3.9776 < x + reach < 4.0284
    d, m = sim._data, sim._model
    names = [{m.geom(g).name for g in c.geom} for c in d.contact[: d.ncon]]
    assert not [n for n in names if any("robot" in g for g in n) and "carpet" not in n]


def test_the_old_field_is_still_there():
    old = Config().field_file.with_name("rebuilt_2026.toml")
    sim = Sim(Config(field_file=old))
    assert sim._field.opening_flats == 0.0
    assert sim.reset(0).robot_pose[0, 0] == pytest.approx(2.4, abs=0.01)
    assert np.allclose(sim.shooting._hub_exits["blue"][0][:, 2], 0.077)
