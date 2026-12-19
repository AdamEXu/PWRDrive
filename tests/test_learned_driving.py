"""Learned tap-to-drive environment: geometry, plant parity, episode logic, seed split."""

from __future__ import annotations

import math
from dataclasses import replace

import numba as nb
import numpy as np
import pytest

from pwrdrive import dynamics as dyn
from pwrdrive.learned_driving import DriveEnv, EnvConfig, Scenario, seeds_for
from pwrdrive.learned_driving import kernel as k
from pwrdrive.learned_driving.baseline import Baseline
from pwrdrive.learned_driving.config import SEED_RANGES, Outcome, Randomization
from pwrdrive.learned_driving.evaluate import run_episodes, summarize
from pwrdrive.learned_driving.field import load_field
from pwrdrive.learned_driving.geometry import (
    boundary_gap,
    obstacle_gap,
    robot_gap,
    route,
    route_table,
    structure_gap,
)
from pwrdrive.sim2d.params import default_params

IN = 0.0254
FIELD = load_field()
F = FIELD.arrays
NOMINAL = EnvConfig().nominal()
HALF = 0.4572


def path(x, y, gx, gy):
    table = np.empty(len(F.nav))
    route_table(F, gx, gy, table)
    return route(F, table, x, y, gx, gy)


def place(env, **values):
    for name, v in values.items():
        env.state[name] = v


# --- field ----------------------------------------------------------------------------


def test_field_matches_the_published_reference_points():
    """WPILib k2025ReefscapeWelded tags sit on the faces of the structures they mark."""
    assert F.length == pytest.approx(17.548, abs=1e-3)
    assert F.width == pytest.approx(8.052, abs=1e-3)
    reef_tags = {
        "reef_blue": [(3.6576, 4.0259), (5.321046, 4.0259), (4.073906, 4.745482)],
        "reef_red": [(13.890498, 4.0259), (12.227306, 4.0259), (12.643358, 3.306318)],
    }
    for name, tags in reef_tags.items():
        o = FIELD.obstacle_names.index(name)
        for x, y in tags:
            assert obstacle_gap(F, o, x, y, 0.0, 0.0) == pytest.approx(0.0, abs=2e-3)
    for x, y in [(0.851154, 0.65532), (16.697198, 7.39648)]:
        assert boundary_gap(F, x, y, 0.0, 0.0) == pytest.approx(0.0, abs=2e-3)


def test_barge_support_is_the_only_structure_on_the_centre_line():
    o = FIELD.obstacle_names.index("barge_center_truss")
    cx, cy = F.length / 2, F.width / 2
    assert obstacle_gap(F, o, cx + 6 * IN + HALF, cy, 0.0, HALF) == pytest.approx(0.0, abs=1e-3)
    assert structure_gap(F, cx, 2.0, 0.0, HALF) > 0.5


# --- collision ------------------------------------------------------------------------


def test_rotated_bumpers_reach_further_than_square_ones():
    """0.05 m off a wall: clear when square to it, in contact when turned 45 degrees."""
    y = HALF + 0.05
    assert structure_gap(F, 8.0, y, 0.0, HALF) == pytest.approx(0.05, abs=1e-9)
    reach = HALF * math.sqrt(2.0)
    assert structure_gap(F, 8.0, y, math.pi / 4, HALF) == pytest.approx(y - reach, abs=1e-9)
    assert robot_gap(0, 0, 0, HALF, 1.0, 0, 0, HALF) == pytest.approx(1.0 - 2 * HALF)
    assert robot_gap(0, 0, 0, HALF, 1.0, 0, math.pi / 4, HALF) < 0.0


def _corners(x, y, yaw, h):
    a = yaw + math.pi / 4 + np.arange(4) * math.pi / 2
    return np.stack((x + h * math.sqrt(2) * np.cos(a), y + h * math.sqrt(2) * np.sin(a)), -1)


def _overlap(p, q):
    """Convex polygon intersection by dense sampling of both outlines."""

    def inside(pts, poly):
        e = np.roll(poly, -1, 0) - poly
        d = pts[:, None] - poly[None]
        return np.all(e[:, 0] * d[..., 1] - e[:, 1] * d[..., 0] >= 0, axis=1)

    t = np.linspace(0, 1, 200)[:, None, None]
    edge = lambda a: (a + t * (np.roll(a, -1, 0) - a)).reshape(-1, 2)  # noqa: E731
    return inside(edge(p), q).any() or inside(edge(q), p).any()


def test_contact_agrees_with_a_brute_force_polygon_test():
    rng = np.random.default_rng(0)
    reef = F.poly_v[0]
    hits = 0
    for _ in range(400):
        a, b = rng.uniform(-math.pi, math.pi, 2)
        dx, dy = rng.uniform(-1.4, 1.4, 2)
        gap = robot_gap(0.0, 0.0, a, HALF, dx, dy, b, 0.42)
        if abs(gap) > 0.01:
            hit = _overlap(_corners(0, 0, a, HALF), _corners(dx, dy, b, 0.42))
            assert hit == (gap < 0)
            hits += hit
        x, y = reef.mean(0) + rng.uniform(-1.7, 1.7, 2)
        gap = obstacle_gap(F, 0, x, y, a, HALF)
        if abs(gap) > 0.01:
            assert _overlap(_corners(x, y, a, HALF), reef) == (gap < 0)
    assert 50 < hits < 350


# --- routing --------------------------------------------------------------------------


def test_route_is_straight_in_the_open_and_goes_around_a_reef():
    length, wx, wy = path(7.0, 1.0, 10.0, 1.5)
    assert (wx, wy) == (10.0, 1.5)
    assert length == pytest.approx(math.hypot(3.0, 0.5))
    x0, x1, y = 2.5, 6.5, F.width / 2
    length, wx, wy = path(x0, y, x1, y)
    # A taut string around a 1.6 m disc over this span is 5.3 m.
    assert 5.2 < length < 5.6
    assert abs(wy - y) > 1.0


def test_route_length_is_continuous_and_vanishes_at_a_docked_target():
    gx, gy = 144.0 * IN - HALF - 0.15, 158.5 * IN
    assert path(gx, gy, gx, gy)[0] == pytest.approx(0.0, abs=1e-9)
    ys = np.linspace(0.8, 7.2, 1500)
    lengths = np.array([path(6.6, y, gx, gy)[0] for y in ys])
    assert np.abs(np.diff(lengths)).max() < 0.10


# --- plant ----------------------------------------------------------------------------


@nb.njit
def _drive(S, K, c):
    k.drive_tick(S[0], K, c[0], c[1], c[2])


def test_drive_matches_the_shared_swerve_force_law():
    env = DriveEnv(1, NOMINAL, autoreset=False)
    env.reset(0, scenarios=Scenario.EMPTY)
    place(env, yaw=0.4, az=0.0)
    base = default_params()
    p = replace(base, module_xy=base.module_xy.astype(np.float64))
    bank = dyn.ModuleBankState.zeros((1,), p, dtype=np.float64)
    yaw, v, w = np.array([0.4]), np.zeros((1, 2)), np.zeros(1)
    rng = np.random.default_rng(3)
    for t in range(300):
        if t % 25 == 0:
            cmd = np.array([*rng.uniform(-2.4, 2.4, 2), rng.uniform(-5, 5)])
        _drive(env.state, env._k, cmd)
        c, s = np.cos(yaw), np.sin(yaw)
        vb = np.stack((c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], w), -1)
        out = dyn.step_modules(
            bank, yaw=yaw, vel_body=vb, cmd_field=cmd[None], p=p, dt=0.02, new_tick=True,
            normal_force=dyn.static_normals((1,), p, np.float64),
        )  # fmt: skip
        f, tau = dyn.body_wrench(out)
        a = f / p.mass
        v = v + 0.02 * np.stack((c * a[:, 0] - s * a[:, 1], s * a[:, 0] + c * a[:, 1]), -1)
        w = w + 0.02 * tau / p.moi
        yaw = dyn.wrap_pi(yaw + 0.02 * w)
        got = env.state[["vx", "vy", "w"]][0].tolist()
        assert got == pytest.approx([v[0, 0], v[0, 1], w[0]], abs=1e-4)


def test_speed_cap_and_command_delay_are_parameters():
    def run(speed, delay):
        rand = replace(
            Randomization.nominal(), max_speed=(speed, speed), command_delay=(delay, delay)
        )
        env = DriveEnv(1, replace(NOMINAL, randomization=rand), autoreset=False)
        env.reset(0, scenarios=Scenario.EMPTY)
        place(env, x=2.5, y=1.2, yaw=0.0, az=0.0, tx=15.0, ty=1.2, tyaw=0.0)
        speeds = []
        for _ in range(25):
            env.step(np.array([[1.0, 1.0, 0.0]]) * [1.0, 0.0, 0.0])
            speeds.append(float(env.state["vx"][0]))
        return speeds

    slow, fast, late = run(2.0, 1), run(3.5, 1), run(3.5, 6)
    assert slow[-1] == pytest.approx(2.0 * 1.034, abs=0.05)
    assert fast[-1] == pytest.approx(3.5 * 1.034, abs=0.05)
    assert late[0] == 0.0 < fast[0]


# --- episodes -------------------------------------------------------------------------


def _one(**values):
    env = DriveEnv(1, NOMINAL, autoreset=False)
    env.reset(0, scenarios=Scenario.EMPTY)
    place(env, az=0.0, yaw=0.0, tx=15.0, ty=1.2, tyaw=0.0, **values)
    return env


def test_wall_contact_ends_the_episode_as_a_structure_hit():
    env = _one(x=8.0, y=HALF + 0.3)
    for _ in range(20):
        _, reward, terminated, truncated, info = env.step([[0.0, -1.0, 0.0]])
        if terminated[0]:
            break
    assert env.state["outcome"][0] == Outcome.HIT_STRUCTURE
    assert terminated[0] and not truncated[0] and info["done"][0]
    assert reward[0] < env.config.reward.collide / 2
    frozen = env.state.copy()
    _, reward, *_ = env.step([[0.0, 1.0, 0.0]])
    assert reward[0] == 0.0 and env.state.tobytes() == frozen.tobytes()


def test_robot_contact_is_reported_separately():
    env = _one(x=6.0, y=1.5)
    place(env, n=1)
    env.state["ox"][0, 0], env.state["oy"][0, 0] = 7.5, 1.5
    env.state["ohalf"][0, 0], env.state["okind"][0, 0] = HALF, k.PARKED
    for _ in range(20):
        _, _, terminated, _, _ = env.step([[1.0, 0.0, 0.0]])
        if terminated[0]:
            break
    assert env.state["outcome"][0] == Outcome.HIT_ROBOT
    assert env.state["hit_closing"][0] > 1.0
    stats = summarize(env.state)
    assert (stats["hit_robot"], stats["hit_structure"]) == (1.0, 0.0)


def test_arrival_needs_position_heading_and_low_speed():
    env = _one(x=14.97, y=1.2)
    place(env, tyaw=0.5)
    _, _, terminated, _, _ = env.step(np.zeros((1, 3)))
    assert not terminated[0]
    place(env, tyaw=0.0, vx=2.0)
    env.step(np.zeros((1, 3)))
    assert env.state["outcome"][0] == Outcome.RUNNING
    env = _one(x=14.97, y=1.2)
    _, reward, terminated, _, _ = env.step(np.zeros((1, 3)))
    assert terminated[0] and env.state["outcome"][0] == Outcome.ARRIVED and reward[0] > 5.0


def test_running_out_of_time_ends_the_episode_for_good():
    """The clock is observed and running out is penalized, so a trainer that bootstrapped
    here would add the value of a state it never visits."""
    env = DriveEnv(4, NOMINAL, autoreset=False)
    env.reset(1, scenarios=Scenario.EMPTY)
    for _ in range(1 + int(NOMINAL.timeout_s / NOMINAL.decision_dt)):
        _, _, terminated, truncated, _ = env.step(np.zeros((4, 3)))
    assert terminated.all() and not truncated.any()
    assert (env.state["outcome"] == Outcome.TIMED_OUT).all()


def test_waiting_out_the_clock_costs_less_than_contact():
    cfg = EnvConfig()
    r = cfg.reward
    steps = cfg.timeout_s / cfg.decision_dt
    assert r.time * steps + r.timeout > r.collide
    assert r.heading_progress * math.pi < r.progress * r.heading_fade


def test_shaping_depends_only_on_where_an_episode_starts_and_ends():
    """Otherwise a policy can loop for reward, such as turning toward the target heading
    close in and away from it further out."""
    r = replace(EnvConfig().reward, time=0.0, proximity=0.0)
    env = DriveEnv(256, replace(NOMINAL, reward=r), autoreset=False)
    env.reset(0, scenarios=Scenario.EMPTY)

    def potential():
        s = env.state
        yaw = np.abs((s["tyaw"] - s["yaw"] + math.pi) % (2 * math.pi) - math.pi)
        near = np.exp(-s["path"] / r.heading_fade)
        return r.progress * s["path"] + r.heading_progress * near * yaw

    start, rng = potential(), np.random.default_rng(0)
    for t in range(60):
        if t % 6 == 0:
            actions = rng.uniform(-0.5, 0.5, (256, 3))
        env.step(actions)
    live = env.state["outcome"] == Outcome.RUNNING
    assert live.sum() > 50
    np.testing.assert_allclose(env.state["ret"][live], (start - potential())[live], atol=1e-9)


# --- scenarios and sensing ------------------------------------------------------------


@pytest.mark.parametrize("scenario", list(Scenario))
def test_scenarios_start_clear_and_others_stay_on_the_field(scenario):
    env = DriveEnv(128, split="validation")
    env.reset(seeds=seeds_for("validation", scenario, 128), scenarios=scenario)
    s = env.state
    start = s.copy()
    assert (s["n"] == 0).all() if scenario == Scenario.EMPTY else (s["n"] >= 1).mean() > 0.95
    for e in s:
        assert structure_gap(F, e["tx"], e["ty"], e["tyaw"], e["half"]) >= 0.149
        assert math.hypot(e["tx"] - e["x"], e["ty"] - e["y"]) >= 2.0
        for j in range(e["n"]):
            args = (e["ox"][j], e["oy"][j], e["oyaw"][j], e["ohalf"][j])
            assert robot_gap(e["x"], e["y"], e["yaw"], e["half"], *args) >= 0.4
            assert robot_gap(e["tx"], e["ty"], e["tyaw"], e["half"], *args) >= 0.3
    for _ in range(60):
        place(env, outcome=0)
        env.step(np.zeros((128, 3)))
    moved = 0.0
    for a, e in zip(start, s, strict=True):
        for j in range(e["n"]):
            assert structure_gap(F, e["ox"][j], e["oy"][j], e["oyaw"][j], e["ohalf"][j]) > -0.06
            step = math.hypot(e["ox"][j] - a["ox"][j], e["oy"][j] - a["oy"][j])
            assert step == 0.0 or e["okind"][j] != k.PARKED
            moved = max(moved, step)
    assert (moved > 2.0) == (scenario not in (Scenario.EMPTY, Scenario.PARKED))


def test_blockers_never_run_into_a_robot_that_stands_still():
    env = DriveEnv(1500, autoreset=False)
    env.reset(seeds=np.arange(9_500_000, 9_501_500, dtype=np.uint64), scenarios=Scenario.BLOCKING)
    for _ in range(100):
        env.step(np.zeros((1500, 3)))
    assert (env.state["outcome"] == Outcome.RUNNING).all()


def test_dropouts_hold_the_last_sighting_and_age_it():
    rand = replace(Randomization.nominal(), dropout_start=(1.0, 1.0), dropout_seconds=(0.4, 0.4))
    env = DriveEnv(32, replace(NOMINAL, randomization=rand), autoreset=False)
    env.reset(0, scenarios=Scenario.WANDER)
    seen = env.state["sx"].copy()
    for _ in range(3):
        obs, *_ = env.step(np.zeros((32, 3)))
    live = env.state["outcome"] == 0
    assert live.sum() > 20
    np.testing.assert_array_equal(env.state["sx"][live], seen[live])
    assert obs[live, k.OBS_OTHERS + 5] == pytest.approx(0.24, abs=1e-6)


def test_observation_describes_the_state():
    env = DriveEnv(256)
    obs = env.reset(5)
    s = env.state
    assert obs.shape == (256, k.OBS_SIZE) and np.isfinite(obs).all()
    np.testing.assert_allclose(obs[:, k.OBS_POS] * F.length, s["x"], atol=1e-5)
    np.testing.assert_allclose(obs[:, k.OBS_TARGET] * k.TARGET_SCALE, s["tx"] - s["x"], atol=1e-5)
    q = k.OBS_OTHERS + k.N_OTHER_OBS * np.arange(5)
    np.testing.assert_array_equal(obs[:, q].sum(1), s["n"])
    d = np.where(obs[:, q] > 0, np.hypot(obs[:, q + 1], obs[:, q + 2]), np.inf)
    with np.errstate(invalid="ignore"):
        assert not (np.diff(d, axis=1) < -1e-6).any()


# --- seeds and determinism ------------------------------------------------------------


def test_training_cannot_touch_evaluation_seeds():
    ranges = sorted(SEED_RANGES.values())
    assert all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:], strict=False))
    env = DriveEnv(4, split="train")
    for split in ("validation", "held_out"):
        with pytest.raises(ValueError, match="train"):
            env.reset(seeds=seeds_for(split, Scenario.EMPTY, 4))
        with pytest.raises(ValueError, match="autoreset"):
            DriveEnv(4, split=split, autoreset=True)
        with pytest.raises(ValueError, match="explicit seeds"):
            DriveEnv(4, split=split).reset()


def test_autoreset_moves_on_to_fresh_training_seeds():
    env = DriveEnv(64, split="train")
    env.reset(0)
    seen, finished = [env.state["seed"].copy()], 0
    rng = np.random.default_rng(0)
    for _ in range(150):
        obs, _, terminated, truncated, info = env.step(rng.uniform(-1, 1, (64, 3)))
        done = info["done"]
        np.testing.assert_array_equal(done, terminated | truncated)
        assert len(info["episodes"]) == done.sum()
        assert (info["episodes"]["outcome"] != Outcome.RUNNING).all()
        assert (env.state["tick"][done] == 0).all()
        finished += done.sum()
        seen.append(env.state["seed"][done].copy())
    seeds = np.concatenate(seen)
    assert finished > 64
    assert len(np.unique(seeds)) == len(seeds)
    assert seeds.max() < SEED_RANGES["train"][1]


def test_an_episode_depends_only_on_its_seed_and_actions():
    rng = np.random.default_rng(0)
    actions = rng.uniform(-0.3, 0.3, (40, 3))
    seeds = np.arange(100, 164, dtype=np.uint64)

    def run(order, threads):
        env = DriveEnv(len(order), autoreset=False, threads=threads)
        env.reset(seeds=seeds[order])
        for a in actions:
            env.step(np.broadcast_to(a, (len(order), 3)))
        return env.state.copy()

    full = run(np.arange(64), 4)
    assert run(np.arange(64), 1).tobytes() == full.tobytes()
    assert run(np.array([7]), 1)[0].tobytes() == full[7].tobytes()


def test_a_reset_forgets_the_previous_episode():
    clean = DriveEnv(2000, autoreset=False)
    dirty = DriveEnv(2000, autoreset=False)
    noise = np.random.default_rng(0).integers(0, 255, dirty.state.nbytes, np.uint8)
    dirty.state.view(np.uint8).reshape(-1)[:] = noise
    seeds = np.arange(9_010_000, 9_012_000, dtype=np.uint64)
    for env in (clean, dirty):
        env.reset(seeds=seeds, scenarios=Scenario.MIXED)
    assert clean.state.tobytes() == dirty.state.tobytes()


def test_bad_actions_are_rejected():
    env = DriveEnv(2)
    with pytest.raises(RuntimeError):
        env.step(np.zeros((2, 3)))
    env.reset(0)
    with pytest.raises(ValueError, match="finite"):
        env.step(np.full((2, 3), np.nan))
    with pytest.raises(ValueError, match=r"\(2, 3\)"):
        env.step(np.zeros((3, 3)))


# --- baseline -------------------------------------------------------------------------


def test_baseline_is_competent_on_validation_seeds():
    def arrive(scenario):
        return summarize(run_episodes(Baseline, scenario, seeds_for("validation", scenario, 60)))[
            "arrived"
        ]

    assert arrive(Scenario.EMPTY) >= 0.95
    assert arrive(Scenario.PARKED) >= 0.80


def test_baseline_gets_past_parked_robots_it_used_to_stop_for():
    """Reachable targets: the first three behind a gap narrower than the preferred berth,
    the rest beside a parked robot."""
    seeds = np.array([7003029, 7003143, 7003234, 7003003, 7003031, 7003157], np.uint64)
    s = run_episodes(Baseline, Scenario.PARKED, seeds, split="train")
    assert (s["outcome"] == Outcome.ARRIVED).sum() >= 5


def test_a_blocker_only_makes_contact_when_its_standoff_allows_it():
    def contact(**blocker):
        n = 200
        env = DriveEnv(n, replace(EnvConfig(), **blocker), split="validation", autoreset=False)
        env.reset(seeds=seeds_for("validation", Scenario.BLOCKING, n), scenarios=Scenario.BLOCKING)
        for _ in range(100):
            env.step(np.zeros((n, 3), np.float32))
        return (env.state["outcome"] == Outcome.HIT_ROBOT).mean()

    assert contact() == 0.0
    assert contact(blocker_standoff=0.0, blocker_lead=0.0, blocker_speed=(1.0, 1.3)) > 0.9
