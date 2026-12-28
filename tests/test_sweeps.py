"""Moving goals: how they are set, what a sweep pays and what the driver sees."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving import sweeps as sw
from pwrdrive.learned_driving.arena import ArenaEnv
from pwrdrive.learned_driving.arena_config import HUMAN_MATCH, ArenaConfig, Lineup
from pwrdrive.learned_driving.config import TICK, Outcome
from pwrdrive.learned_driving.human_config import game
from pwrdrive.learned_driving.human_train import REST
from pwrdrive.learned_driving.kernel import TARGET_SCALE
from pwrdrive.learned_driving.sweeps import Sweeps
from pwrdrive.learned_driving.train_v6 import NEW_PHYSICS, V6_REWARD

N = 256


def world(n=N, sweeps=None, *, lineups=Lineup.EMPTY, autoreset=False, split="train", **kw):
    config = ArenaConfig(
        field_path=game("2026").field_path, human_game="2026", reward=V6_REWARD,
        lineup_weights=REST, lane_price=True, sweeps=sweeps or Sweeps(share=1.0),
        **(NEW_PHYSICS | kw),
    )  # fmt: skip
    env = ArenaEnv(n, config, split=split, autoreset=autoreset, threads=4)
    return env, env.reset(0, lineups=lineups)


def drive(env, steer, steps=2000):
    """Has slot 0 of each world driven by `steer(state)`, a field-frame velocity and turn rate as
    shares of the largest; returns the episodes."""
    actions = np.zeros((env.num_worlds, ak.MAX_ROBOTS, 3), np.float32)
    for _ in range(steps):
        actions[:, 0] = steer(env.state)
        env.step(actions)
        if (env.state["outcome"] != 0).all():
            break
    return env.records()


def follower(share=1.0, nose=0.0, turn=True):
    def steer(s):
        dx, dy = s["wx"][:, 0] - s["x"][:, 0], s["wy"][:, 0] - s["y"][:, 0]
        d = np.maximum(np.hypot(dx, dy), 1e-6)
        err = np.arctan2(dy, dx) + nose - s["yaw"][:, 0]
        err = np.arctan2(np.sin(err), np.cos(err))
        speed = share * np.minimum(d / 0.3, 1.0)
        return np.stack((speed * dx / d, speed * dy / d, np.clip(0.4 * err, -0.6, 0.6) * turn), 1)

    return steer


def test_goals_come_on_time_and_ahead_within_the_field():
    env, _ = world(sweeps=Sweeps(share=1.0, cells=0.0))
    s = env.state
    assert (s["s_on"] > 0).mean() > 0.97
    goal = np.stack((s["tx"][:, 0], s["ty"][:, 0]), 1)
    changed = np.zeros(N, int)
    gaps, ahead = [], []
    actions = np.zeros((N, ak.MAX_ROBOTS, 3), np.float32)
    steer = follower()
    for k in range(1, 60):
        actions[:, 0] = steer(env.state)
        env.step(actions)
        live = (env.state["outcome"] == 0) & (env.state["s_on"] > 0)
        now = np.stack((env.state["tx"][:, 0], env.state["ty"][:, 0]), 1)
        moved = live & (np.abs(now - goal).max(1) > 0)
        first = changed == 0
        gaps += list((k - changed)[moved & ~first])
        path = moved & (env.state["s_on"] < sw.LEAPS) & (env.state["s_tip"] < env.state["s_n"] - 1)
        at = np.stack((env.state["x"][:, 0], env.state["y"][:, 0]), 1)
        ahead += list(np.hypot(*(now - at).T)[path])
        changed[moved], goal = k, now
    gaps = np.array(gaps)
    assert gaps.min() >= 5
    assert np.isin(gaps, (5, 6, 7)).mean() > 0.8
    assert 0.40 <= gaps[gaps < 8].mean() * 0.08 <= 0.56
    assert np.percentile(ahead, 10) > 1.2 and np.percentile(ahead, 90) < 3.2
    size = env.state["tx"][:, 0], env.state["ty"][:, 0]
    assert min(a.min() for a in size) > 0.0


def test_sweeps_end_without_a_verdict_and_never_arrive_or_time_out():
    env, _ = world()
    e = drive(env, follower())
    on = e["s_on"] > 0
    assert not np.isin(e["outcome"][on], (Outcome.ARRIVED, Outcome.TIMED_OUT)).any()
    assert (e["outcome"][on] == Outcome.SWEPT).mean() > 0.8
    env, _ = world()
    actions = np.zeros((N, ak.MAX_ROBOTS, 3), np.float32)
    for _ in range(900):
        _, _, terminated, truncated, _ = env.step(actions)
        over = env.state["outcome"] == Outcome.SWEPT
        assert not terminated[over, 0].any()
        assert truncated[over & (env.state["outcome"] != 0), 0].all()
        if over.any():
            break
    assert over.any()


def test_a_defender_is_cut_off_and_not_ended_when_the_sweep_of_its_mark_ends():
    env, _ = world(lineups=Lineup.DUEL)
    actions, seen = np.zeros((N, ak.MAX_ROBOTS, 3), np.float32), 0
    for _ in range(900):
        _, _, terminated, truncated, _ = env.step(actions)
        s = env.state
        over = (s["outcome"] == Outcome.SWEPT) & (s["role"][:, 1] == ak.DEFENDER)
        assert not terminated[over, 1].any() and truncated[over, 1].all()
        seen += over.sum()
        if seen:
            break
    assert seen


@pytest.mark.parametrize(
    "bad",
    [{"cap": (0.0, 0.0)}, {"trip_cap": (2.0, 1.0)}, {"ahead": (-1.0, 3.0)}, {"period": (0, 7)}],
)
def test_ranges_that_make_no_sense_are_refused(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        Sweeps(share=1.0, **bad)


def test_caps_change_on_the_way_and_never_pass_the_robots_top_speed():
    env, _ = world(sweeps=Sweeps(share=1.0, fickle=1.0, change=0.5))
    top = env.state["s_top"].copy()
    seen = [env.state["max_speed"][:, 0].copy()]
    drive_one = np.zeros((N, ak.MAX_ROBOTS, 3), np.float32)
    for _ in range(40):
        env.step(drive_one)
        seen.append(env.state["max_speed"][:, 0].copy())
    seen = np.array(seen)
    assert ((np.diff(seen, axis=0) != 0).any(0)).mean() > 0.8
    assert (seen <= top + 1e-9).all() and seen.min() >= 0.8 - 1e-9
    env, _ = world(sweeps=Sweeps(trip_caps=1.0, trip_cap=(1.8, 1.8)))
    assert (env.state["s_on"] == 0).all()
    np.testing.assert_allclose(env.state["max_speed"][:, 0], 1.8)


STYLES = {
    "nose": follower(),
    "strafe": follower(nose=0.5 * math.pi),
    "backwards": follower(nose=math.pi),
    "never_turns": follower(turn=False),
    "crawl": follower(share=0.25),
    "still": lambda s: np.zeros((len(s), 3)),
    "spin": lambda s: np.tile([0.0, 0.0, 1.0], (len(s), 1)),
    "circle": lambda s: np.stack(
        (np.cos(2.0 * s["tick"] * TICK), np.sin(2.0 * s["tick"] * TICK), 0.4 + 0.0 * s["tick"]), 1
    ),
}


def swept_by(name, seconds=5.0):
    env, _ = world(sweeps=Sweeps(share=1.0, fickle=0.0, moving=0.0))
    drive(env, STYLES[name], int(seconds / 0.08))
    return env.state[env.state["s_on"] > 0].copy()


def paid(name, seconds=5.0):
    s = swept_by(name, seconds)
    # No scripted driver here looks where it is going, so all of them crash now and then.
    return float(s["ret"][s["outcome"] != Outcome.HIT_STRUCTURE, 0].mean())


def test_nothing_pays_like_following_nose_first():
    returns = {name: paid(name) for name in STYLES}
    best = returns.pop("nose")
    for name, r in returns.items():
        assert r < best - 2.0, (name, r, best)


def test_the_nose_cost_grows_all_the_way_and_is_a_cost_only():
    err = np.linspace(0.0, math.pi, 100)
    cost = np.array([sw.nose_off(a) for a in err])
    assert cost[0] == 0.0 and cost[-1] == pytest.approx(1.0)
    assert (np.diff(cost)[4:] > 0.0).all() and cost.min() >= 0.0
    assert sw.nose_off(-1.0) == sw.nose_off(1.0)


def test_trips_beside_sweeps_are_paid_as_before():
    a, _ = world(sweeps=Sweeps())
    b, _ = world(sweeps=Sweeps(nose=-50.0, touch=-50.0))
    for env in (a, b):
        drive(env, follower(), 100)
    np.testing.assert_array_equal(a.state["ret"], b.state["ret"])
    assert (a.state["s_on"] == 0).all()


def test_the_driver_is_told_that_its_goal_moves_and_by_how_much():
    env, obs = world()
    on = env.state["s_on"] > 0
    q = ak.OBS_GOAL
    assert (obs[on, 0, q] == 1.0).all() and (obs[on, 0, q + 1 : q + 3] == 0.0).all()
    before = env.state["tx"][:, 0].copy()
    for _ in range(7):
        obs, *_ = env.step(np.zeros((N, ak.MAX_ROBOTS, 3), np.float32))
        live = on & (env.state["outcome"] == 0)
        dx = env.state["tx"][:, 0] - before
        fresh = live & (dx != 0.0)
        np.testing.assert_allclose(obs[fresh, 0, q + 1], dx[fresh] / TARGET_SCALE, atol=1e-6)
        before = env.state["tx"][:, 0].copy()
    env, obs = world(sweeps=Sweeps())
    assert (obs[:, 0, q : q + 3] == 0.0).all()


def test_sensed_only_hides_launch_acceleration_and_touches_and_nothing_else():
    seen = {}
    for hide in (False, True):
        env, obs = world(sweeps=Sweeps(), lineups=HUMAN_MATCH, sensed_only=hide)
        rng = np.random.default_rng(3)
        rows = [obs[:, 0].copy()]
        for _ in range(80):
            act = rng.uniform(-1, 1, (N, ak.MAX_ROBOTS, 3)).astype(np.float32)
            obs, *_ = env.step(act)
            rows.append(obs[:, 0].copy())
        seen[hide] = np.array(rows)
    differs = np.unique(np.nonzero(seen[False] != seen[True])[2])
    tracks = ak.OBS_TRACKS + ak.TRACK_SIZE * np.arange(ak.MAX_ROBOTS - 1) + 16
    allowed = {ak.OBS_TOUCH, ak.OBS_TOUCH + 1, *tracks}
    launch = sorted(set(differs.tolist()) - allowed)
    assert len(launch) == 1
    assert np.unique(seen[True][:, :, launch[0]]).size == 1
    assert np.unique(seen[False][:, :, launch[0]]).size > 100
    assert (seen[True][:, :, ak.OBS_TOUCH : ak.OBS_TOUCH + 2] == 0.0).all()
    assert (seen[False][:, :, ak.OBS_TOUCH : ak.OBS_TOUCH + 2] != 0.0).any()
    assert (seen[True][:, :, tracks] == 0.0).all() and (seen[False][:, :, tracks] != 0.0).any()
