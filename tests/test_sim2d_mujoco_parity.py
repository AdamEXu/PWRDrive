"""The 2D simulator stays as close to MuJoCo as `python -m pwrdrive.sim2d.parity` last reported."""

import numpy as np
import pytest

from pwrdrive.sim2d import physics as ph
from pwrdrive.sim2d.bumpers import BumperSim
from pwrdrive.sim2d.parity import fixture, table
from pwrdrive.sim2d.parity.mujoco_ref import run
from pwrdrive.sim2d.parity.new import run_new, run_trainer
from pwrdrive.sim2d.parity.scenarios import VARIANTS, cases
from pwrdrive.sim2d.robots import BLOCKED, GAP, SEEN, load_robots

SLACK = {"position": 0.005, "heading": 0.005, "speed": 0.01}
CASES = cases("test")
FIRST = list(range(0, len(CASES), VARIANTS))


@pytest.fixture(scope="module")
def kept():
    return fixture.read()


@pytest.fixture(scope="module")
def ours(kept):
    return run_new(CASES, kept[0])


def test_no_manoeuvre_is_worse_than_reported(kept, ours):
    ref, reported = kept
    worse = []
    for now, was in zip(table.rows(CASES, ref, ours), reported, strict=True):
        assert now["name"] == was["name"]
        for k, slack in SLACK.items():
            if (now[k] > np.array(was[k]) + slack).any():
                worse.append(f"{now['name']} {k}: {now[k].tolist()} was {was[k]}")
        for side in (1, 2):
            if now["contact"][side] > was["contact"][side]:
                worse.append(f"{now['name']} contacts: {now['contact']} was {was['contact']}")
    assert not worse, "\n".join(worse)


@pytest.mark.parametrize("omega", [-2.0, 2.0])
def test_module_reversal_uses_the_previous_yaw_in_free_motion(omega):
    sim = BumperSim(2, 1, randomize=False)
    sim.reset(np.array([[[3.0, 2.0, omega * ph.DT / 2]]]), np.array([0, 0]))
    sim.set_plant(latency=0)
    sim.state.vel[:, 0, 2] = omega
    sim.state.touch[1, 0] = ph.ROBOT
    # Module 0 points along +x. At yaw zero its forward speed would just cancel, so
    # the old and new yaws put its target on opposite sides of 90 degrees.
    s = sim.step(np.tile([omega * sim.motor.arm, 1.0, omega], (2, 1, 1)))
    assert s.set_v[0, 0, 0] * omega < 0
    assert s.set_v[1, 0, 0] * omega > 0  # Still on the contact solver's timing.
    assert not s.touch.any()


def test_delay_and_jitter_stays_within_a_millimetre(kept, ours):
    delayed = [i for i, case in enumerate(CASES) if case.name == "delay_and_jitter"]
    error = table.errors(kept[0], ours)["position"][delayed, :, 0]
    assert error.max() < 1e-3


def test_the_trainers_kernel_moves_robots_the_same_way(kept, ours):
    todo = [i for i in FIRST if CASES[i].name != "delay_and_jitter"]
    got = run_trainer([CASES[i] for i in todo], {k: v[todo] for k, v in kept[0].items()})
    np.testing.assert_allclose(got["pose"], ours["pose"][todo], atol=2e-3)


@pytest.mark.parametrize("name", ["slalom", "wall_45", "push_offset", "bump_fast"])
def test_mujoco_still_does_what_was_kept(kept, name):
    i = next(i for i in FIRST if CASES[i].name == name)
    n = len(CASES[i].start)
    got = run(CASES[i])["pose"][list(fixture.KEPT)]
    np.testing.assert_allclose(got, kept[0]["pose"][i, list(fixture.KEPT), :n], atol=1e-3)


def test_an_episode_depends_on_its_seed_alone():
    rng = np.random.default_rng(0)
    start = np.array([[[3.0, 2.0, 0.1], [2.0, 5.5, 1.0]]] * 6) + rng.uniform(-0.2, 0.2, (6, 2, 3))
    cmd = rng.uniform(-3, 3, (60, 6, 2, 3))
    whole, part = BumperSim(6, 2, friction=(0.0, 0.6)), BumperSim(2, 2, friction=(0.0, 0.6))
    whole.reset(start, np.arange(6))
    part.reset(start[[4, 1]], np.array([4, 1]))
    for c in cmd:
        whole.step(c)
        part.step(c[[4, 1]])
    np.testing.assert_array_equal(whole.state.pose[[4, 1]], part.state.pose)
    assert len(np.unique(whole.plant.mass)) == 12


ROBOTS = """
[[robot]]
name = "gap"
team = 0
season = 2026
source = "test"
frame = [0.8, 0.8]
bumper = [1.0, 1.0]
covered = {front = [[-0.5, -0.2], [0.2, 0.5]]}
blocked = {left = [[-0.1, 0.3]]}
"""


def test_a_gap_in_the_bumper_is_a_gap(tmp_path):
    """A post 0.1 m wide goes 0.1 m further into the gap than into the bumper beside it."""
    path = tmp_path / "robots.toml"
    path.write_text(ROBOTS)
    table_ = load_robots(path)
    post = ph.Field(*ph.solids([ph.box(2.0, 0.0, 0.05, 0.05)]), 1, np.zeros((0, 4)), 0.0, 0.05, 0.0)
    sim = BumperSim(2, 1, table=table_, field=post, randomize=False)
    sim.reset(np.array([[[0.0, 0.0, 0.0]], [[0.0, 0.35, 0.0]]]), np.zeros(2, int), kinds=0)
    x = np.full(2, np.nan)
    for _ in range(150):
        s = sim.step(np.tile([1.0, 0.0, 0.0], (2, 1, 1)))
        x = np.where(np.isnan(x) & (s.touch[:, 0] != 0), s.pose[:, 0, 0], x)
    assert x[0] - x[1] == pytest.approx(0.1, abs=0.03)
    seen = sim.outlines()
    assert sorted(set(seen.state[0, 0].tolist())) == [-1, GAP, SEEN, BLOCKED]


def test_the_table_holds_real_robots_only():
    t = load_robots()
    ours = [n.startswith("4765 ") for n in t.names]
    assert sum(ours) == 3 and len(t.names) > 30
    np.testing.assert_allclose(t.ours, np.array(ours) / 3)
    assert t.weight[ours].sum() == pytest.approx(t.weight[~np.array(ours)][0], rel=1e-3)
    assert (t.size > 0.6).all() and (t.size < 1.2).all()


HELD_OUT = {
    "2022-3737", "2023-695", "2024-1261", "2024-4828", "2025-525", "2025-4192", "2025-4795",
    "2026-316", "2026-359", "2026-1768", "2026-5847",
}  # fmt: skip


def test_no_held_out_robot_is_drawn():
    from pwrdrive.learned_driving.bumper_tick import bumper_record

    t = load_robots()
    held = np.array([n in HELD_OUT for n in t.names])
    assert held.sum() == len(HELD_OUT) == 11
    np.testing.assert_array_equal(t.weight == 0.0, held)
    drawn = np.diff(bumper_record(True, False)[0]["cdf"][: len(t.names)], prepend=0.0)
    np.testing.assert_allclose(drawn, t.weight, atol=1e-12)


def test_the_arena_draws_our_robot_first_and_any_robot_after_it():
    from pwrdrive.learned_driving.arena import ArenaEnv
    from pwrdrive.learned_driving.arena_config import ArenaConfig, Lineup
    from pwrdrive.learned_driving.human_config import game

    e = ArenaEnv(200, ArenaConfig(field_path=game("2026").field_path, physics="mujoco"), threads=1)
    e.reset(5, lineups=Lineup.MATCH)
    kind = e.state["b_kind"][:, 0].copy()
    here = np.arange(kind.shape[1]) < e.state["n"][:, None]
    assert set(kind[:, 0]) == {0, 1, 2}
    assert len(set(kind[here])) > 30
    e.reset(5, lineups=Lineup.MATCH)
    np.testing.assert_array_equal(e.state["b_kind"][:, 0], kind)


def test_the_catalogue_is_converted_side_by_side():
    from pwrdrive.sim2d.catalogue import covered

    at = {"length": 1000, "covered": [[0, 200], [210, 300], [600, 1000]]}
    assert covered("front", at) == [[-0.5, -0.1], [0.2, 0.5]]
