"""The kit that holds another simulator against MuJoCo (pwrdrive/simref)."""

import copy
from dataclasses import replace

import numpy as np
import pytest

from pwrdrive.simref import Frame, Robot, Scenario, run
from pwrdrive.simref.behaviours import ALL
from pwrdrive.simref.behaviours.base import ball
from pwrdrive.simref.catalogue import CATALOGUE, line
from pwrdrive.simref.scenario import load, save
from pwrdrive.simref.score import compare, failures, score, table
from pwrdrive.simref.starts import bad_starts, overlaps
from pwrdrive.simref.store import HERE, fingerprint, landed, read

HAND_MADE = "ball rolling"


class Toy:
    """Balls that slow down at a rate, and robots that go where they are told. No walls."""

    features = frozenset()

    def __init__(self, drag=0.4):
        self.drag = drag

    def start(self, s):
        self.pose = np.array([r.pose for r in s.robots], float).reshape(-1, 3)
        balls = np.array(s.balls, float).reshape(-1, 6)
        self.p, self.v = balls[:, :3], balls[:, 3:]
        # A sliding ball loses 2/7 of its speed before it rolls.
        self.v[:] *= 5 / 7
        return self.frame(np.zeros_like(self.pose))

    def frame(self, vel):
        n = len(self.p)
        return Frame(
            pose=self.pose.copy(),
            vel=vel,
            ball_pos=self.p.copy(),
            ball_vel=self.v.copy(),
            ball_state=np.zeros(n, np.uint8),
            ball_owner=np.full(n, -1, np.int16),
        )

    def step(self, c):
        self.pose = self.pose + c.chassis * 0.02
        self.v *= np.exp(-self.drag * 0.02)
        self.p += self.v * 0.02
        return self.frame(c.chassis)


@pytest.fixture(scope="module")
def reference():
    return read(HERE / "reference")


@pytest.fixture(scope="module")
def check():
    return read(HERE / "check")


def played(sim, name, runs=6):
    b = ALL[name]
    got = {c: {m: [] for m in b.metrics} for c in b.conditions}
    for s in b.scenarios("check", runs):
        for m, v in b.measure(run(sim, s)).items():
            got[s.condition][m].append([float(x) for x in np.atleast_1d(v)])
    return {name: {"conditions": got}}


def test_a_simulator_without_mujoco_can_be_scored(reference):
    near = score(reference, played(Toy(), HAND_MADE))
    far = score(reference, played(Toy(drag=0.4 * 1.3), HAND_MADE))
    late = [r for r in near if "4 s" in r.metric]
    assert late and all(r.ok for r in late)
    assert any(not r.ok for r in far if "4 s" in r.metric)


def test_mujoco_passes_on_other_seeds(reference, check):
    results = score(reference, check)
    assert {r.behaviour for r in results} == set(reference)
    assert not failures(results, reference), table(results, reference)


def test_every_behaviour_has_a_reference(reference, check):
    for name, b in ALL.items():
        if "aim" in b.needs:
            continue
        for kept in (reference, check):
            assert set(kept[name]["conditions"]) == set(b.conditions)
        if not all(landed(s) for s in b.stale) or not b.stale:
            assert bool(kept[name]["provisional"]) == bool(b.stale)


def test_a_shift_and_a_wider_spread_are_both_seen():
    name = "human player feeding"
    metric = "speed"
    rng = np.random.default_rng(1)
    draw = lambda mean, sd: [[float(v) for v in rng.normal(mean, sd, 10)] for _ in range(24)]  # noqa: E731
    base = draw(1.0, 0.2)
    c = ALL[name].conditions[0]
    judge = lambda other: compare(name, c, metric, base, other, np.random.default_rng(0)).ok  # noqa: E731
    assert judge(draw(1.0, 0.2))
    assert not judge(draw(1.2, 0.2))
    assert not judge(draw(1.0, 0.5))
    assert not judge([[] for _ in base])


def test_a_scenario_survives_the_file(tmp_path):
    s = ALL["robot pushing a pile"].scenarios("check", 1)[0]
    save(tmp_path / "s.gz", [s])
    again = load(tmp_path / "s.gz")[0]
    assert fingerprint([again]) == fingerprint([s])


def test_a_fingerprint_ignores_rounding_but_not_a_moved_ball():
    s = ALL["ball hitting a ball"].scenarios("check", 1)[0]
    (x, *rest), *others = s.balls

    def print_with(x):
        return fingerprint([replace(s, balls=[(x, *rest), *others])])

    assert print_with(float(np.nextafter(x, 9.0))) == fingerprint([s])
    assert print_with(x + 0.001) != fingerprint([s])


def test_mujoco_adapter_follows_the_scenario():
    from pwrdrive.simref.api import FIELD, FLYING, HELD, IN_HUB
    from pwrdrive.simref.mujoco_sim import MujocoSim

    shot = ALL["shot from standstill"].scenarios("reference", 1)[1]
    sim = MujocoSim()
    rec = run(sim, shot)
    assert np.abs(rec.pose[0, 0] - shot.robots[0].pose).max() < 0.01
    assert [len(rec.went(HELD, FLYING, 0)), len(rec.went(FLYING, IN_HUB, 0))] == [3, 3]
    assert len(rec.went(IN_HUB, FIELD)) >= 1
    again = run(sim, copy.deepcopy(shot))
    assert np.array_equal(rec.ball_pos, again.ball_pos)


@pytest.mark.parametrize("name", ["mujoco_sim:MujocoSim", "2d"])
def test_balls_given_at_the_muzzle_leave_no_faster_than_the_robot_feeds(name):
    from pwrdrive.config.models import Config
    from pwrdrive.simref.api import FLYING, HELD
    from pwrdrive.simref.scenario import AT_MUZZLE
    from pwrdrive.simref.store import simulator

    where = "pwrdrive.sim2d.simref:Sim2d" if name == "2d" else f"pwrdrive.simref.{name}"
    gives = [(60 + 3 * k, 0, AT_MUZZLE) for k in range(4)]
    s = Scenario("", "", 0, 300, [Robot("blue", (2.0, 4.6, 0.0))], gives=gives, spare=4)
    left = [c.tick for c in run(simulator(where), s).went(HELD, FLYING, 0)]
    assert len(left) >= 3
    assert np.diff(left).min() * 0.02 >= Config().feed_times(0)[1] - 0.02


def test_a_robot_with_nothing_to_do_stands_still():
    s = Scenario("", "", 0, 10, [Robot("blue", (8.0, 4.0, 0.0))])
    assert np.allclose(run(Toy(), s).pose[-1], (8.0, 4.0, 0.0))


def test_a_scene_without_robots_plays():
    from pwrdrive.simref.mujoco_sim import MujocoSim

    scene = ALL["ball rolling"].scenarios("check", 1)[0]
    assert not scene.robots
    rec = run(MujocoSim(), scene)
    assert np.linalg.norm(rec.ball_pos[-1, 0, :2] - rec.ball_pos[0, 0, :2]) > 0.5


def test_every_condition_starts_clear_of_the_field_and_of_other_robots():
    assert not bad_starts(ALL, runs=2)


@pytest.mark.parametrize(
    "robots, balls, found",
    [
        ([(10.27, -0.4, 0.5)], [], "robot 0 off the field"),
        ([(10.27, 0.4, 0.0)], [], "robot 0 overlap"),
        ([(8.0, 4.0, 0.0), (8.6, 4.3, 0.0)], [], "does not start"),
        ([], [ball(4.6, 4.0, 0.5)], "ball 0 and"),
        ([(8.0, 4.0, 0.0)], [ball(8.3, 4.0, 0.2)], "ball 0 and robot 0"),
        ([], [ball(-3.0, 4.0)], "ball 0 off the field"),
        ([(8.0, 4.0, 0.0), (9.5, 4.0, 0.0)], [ball(6.0, 4.0)], None),
    ],
)
def test_a_start_inside_something_is_found(robots, balls, found):
    from pwrdrive.simref.mujoco_sim import MujocoSim

    s = Scenario("", "", 0, 10, [Robot("blue", p) for p in robots], balls)
    bad = overlaps(MujocoSim(), s)
    assert any(found in b for b in bad) if found else not bad


def test_a_start_is_judged_before_the_robots_settle():
    from pwrdrive.simref.mujoco_sim import MujocoSim

    sim, clear = MujocoSim(), [Robot("blue", (8.0, 4.0, 0.0)), Robot("blue", (9.5, 4.0, 0.0))]
    assert not overlaps(sim, Scenario("", "", 0, 10, clear))
    close = [clear[0], Robot("blue", (8.0, 4.8, 0.0))]
    assert "robot 0 and robot 1 overlap" in overlaps(sim, Scenario("", "", 0, 10, close))[0]


def test_the_catalogue_points_at_code_and_scenarios_that_exist():
    for e in (e for rows in CATALOGUE.values() for e in rows):
        assert all(line(w) for w in e.where.split(","))
        if not e.measured.startswith("-"):
            assert all(any(part.strip() in n for n in ALL) for part in e.measured.split(","))


def test_a_match_is_the_one_the_app_plays():
    from pwrdrive.app.cli import _build_auton_sources, _build_sources, _controls_from_sources
    from pwrdrive.core.sim import Sim
    from pwrdrive.simref.drivers import config_of
    from pwrdrive.simref.mujoco_sim import MujocoSim

    match = ALL["the other robots in the first minute"].scenarios("reference", 1)[0]
    match.ticks = 250
    rec = run(MujocoSim(), match)
    config = config_of(match)
    sim = Sim(config)
    sim.reset(match.seed)
    sim.start_match()
    state = sim.state()
    sources, autons = _build_sources(config, None), _build_auton_sources(config)
    for _ in range(match.ticks):
        state = sim.step(_controls_from_sources(sources, state, len(match.robots), autons))
    assert np.abs(state.robot_pose[:, :2] - rec.pose[-1][:, :2]).max() < 1e-6
    assert list(state.robot_hopper) == list(rec.held[-1])
