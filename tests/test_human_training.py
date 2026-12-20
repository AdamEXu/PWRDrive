"""Training among human-like robots: what they know, who pays for contact, what is kept apart."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from pwrdrive.learned_driving import config
from pwrdrive.learned_driving.arena import ArenaEnv
from pwrdrive.learned_driving.arena_config import (
    HUMAN_MATCH,
    MAX_ROBOTS,
    ArenaConfig,
    ArenaReward,
    Behaviour,
    Bump,
    Lineup,
    Role,
)
from pwrdrive.learned_driving.config import SEED_RANGES, seeds_for
from pwrdrive.learned_driving.human_config import PROFILES, HumanConfig, flat, game
from pwrdrive.learned_driving.human_data.split import load
from pwrdrive.learned_driving.human_population import (
    TEST,
    TEST_PROFILES,
    TOP_SPEED,
    TRAIN,
    VALIDATION,
    humans,
    population,
)

COSTS = ArenaReward(bump_still=-3.0, bump_team=-2.0, bump_opponent=-1.0, protected=-5.0)


def human_worlds(n, **kw):
    env = ArenaEnv(n, ArenaConfig(human_game="2025", **kw), split="validation", threads=2)
    env.reset(seeds=seeds_for("validation", HUMAN_MATCH, n), lineups=HUMAN_MATCH)
    return env


def drive(env, steps, push):
    a = np.zeros((env.num_worlds, MAX_ROBOTS, 3), np.float32)
    a[:, 0] = push
    for _ in range(steps):
        env.step(a)
    return env.state


def test_human_like_robots_cannot_know_the_drivers_goal():
    plain, moved = (human_worlds(48, human_defended=1.0) for _ in range(2))
    for q in ("tx", "ty", "wx", "wy"):
        moved.state[q][:, 0] = 1.0
    a, b = (drive(env, 30, (0.2, 0.1, 0.0)) for env in (plain, moved))
    assert (a["role"] == Role.DEFENDER).any()
    running = (a["outcome"] == 0) & (b["outcome"] == 0)
    assert running.sum() > 20
    np.testing.assert_array_equal(a["x"][running], b["x"][running])


def two_robots(x1, *, team=1, vx0=0.0, vx1=0.0, calm=1.0, **kw):
    """The primary at (12, 2) and one parked robot on its line, with nothing else around."""
    env = ArenaEnv(1, ArenaConfig(**kw), split="validation", threads=1)
    env.reset(seeds=seeds_for("validation", Lineup.PARKED, 1), lineups=Lineup.PARKED)
    s = env.state
    s["n"], s["team"][0, 1] = 2, team
    s["x"][0, :2], s["y"][0, :2], s["yaw"][0, :2] = (12.0, x1), 2.0, 0.0
    s["vx"][0, :2], s["calm"][0, 1] = (vx0, vx1), calm
    s["az"][0], s["half"][0, :2] = 0.0, 0.45
    s["tx"][0, 0], s["ty"][0, 0] = 2.0, 7.0
    return env


@pytest.mark.parametrize(
    ("team", "calm", "kind"),
    [(1, 1.0, Bump.STILL), (0, 0.0, Bump.TEAMMATE), (1, 0.0, Bump.OPPONENT)],
)
def test_the_robot_that_runs_into_another_pays(team, calm, kind):
    rewards = {}
    for name, reward in (("free", ArenaReward()), ("priced", COSTS)):
        env = two_robots(13.2, team=team, vx0=2.0, vx1=0.35 if calm == 0.0 else 0.0, reward=reward)
        rewards[name] = 0.0
        for _ in range(8):
            _, r, *_ = env.step(np.zeros((1, MAX_ROBOTS, 3), np.float32) + (1.0, 0.0, 0.0))
            rewards[name] += r[0, 0]
    bumps = env.state["bumps"][0, 0]
    assert bumps[kind] == bumps.sum() == 1
    price = getattr(COSTS, f"bump_{('still', 'team', 'opponent')[kind]}")
    assert price <= rewards["priced"] - rewards["free"] <= 0.5 * price


def test_the_robot_that_is_run_into_does_not():
    totals = []
    for reward in (replace(COSTS, rub=-5.0, hit=9.0), ArenaReward(hit=0.0)):
        env = two_robots(13.2, vx1=-3.0, reward=replace(reward, victim_share=0.0))
        totals.append(0.0)
        for _ in range(8):
            _, r, *_ = env.step(np.zeros((1, MAX_ROBOTS, 3), np.float32))
            totals[-1] += r[0, 0]
    s = env.state
    assert s["contact_s"][0, 0] > 0 and s["bumps"][0, 0].sum() == 0 and s["rub_s"][0, 0] == 0
    assert totals[0] == pytest.approx(totals[1], abs=1e-3)


def test_bumping_an_opponent_in_its_own_zone_is_counted_apart():
    g = game("2025")
    zone = g.rules.zones[g.rules.names.index("barge zone")]
    sides = zone[4 : 4 + 3 * int(zone[3])].reshape(-1, 3)
    F = g.field.arrays
    for x, inside in ((8.8, True), (6.6, False)):
        env = two_robots(x, reward=COSTS, human_game="2025")
        s = env.state
        s["x"][0, 0], s["vx"][0, 0] = x - 1.2, 2.0
        s["y"][0, :2] = F.width - 6.5
        spot = np.array([F.length - x, 6.5])
        assert (sides[:, :2] @ spot <= sides[:, 2]).all() == inside
        for _ in range(8):
            env.step(np.zeros((1, MAX_ROBOTS, 3), np.float32) + (1.0, 0.0, 0.0))
        assert s["bumps"][0, 0].sum() == 1
        assert s["protected"][0, 0] == inside


def test_worlds_can_begin_defended_or_with_robots_parked():
    s = human_worlds(64, human_defended=1.0).state
    first = s["role"] == Role.DEFENDER
    assert (first.sum(1) == 1).all() and (s["team"][first] == 1).all() and (s["mark"][first] == 0).all()  # noqa: E501 # fmt: skip
    s = human_worlds(64, human_parked=1.0).state
    others = np.arange(1, MAX_ROBOTS) < s["n"][:, None]
    assert (s["behaviour"][:, 1:][others] == Behaviour.PARKED).all()


def test_populations_repeat_differ_and_stay_sensible():
    base = game("2025").habits
    assert population(base, TRAIN, 5) == population(base, TRAIN, 5)
    vectors = [flat(population(base, k, i)) for k in (TRAIN, VALIDATION, TEST) for i in range(30)]
    assert len(np.unique(np.round(vectors, 9), axis=0)) == 90
    for i in range(400):
        p = population(base, TRAIN, i, fast=i % 2 == 0)
        for name in HumanConfig.__slots__:
            value = getattr(p, name)
            if isinstance(value, tuple) and len(value) == 2:
                assert 0.0 <= value[0] <= value[1], name
        assert max(*p.defenders, p.keen[1], p.effort[1], p.obey[1]) <= 1.0


def test_fast_populations_drive_faster_but_not_faster_than_real_robots():
    base = game("2025").habits
    speeds = {}
    for fast in (False, True):
        env = human_worlds(300)
        habits = population(base, TEST, 0, fast=True) if fast else None
        env.set_humans(humans(habits=habits, fast=fast))
        env.reset(seeds=seeds_for("validation", HUMAN_MATCH, 300), lineups=HUMAN_MATCH)
        s = drive(env, 35, (0.0, 0.0, 0.0))
        v = np.hypot(s["vx"], s["vy"])[:, 1:]
        speeds[fast] = np.percentile(v[v > 0.3], 75)
        assert s["max_speed"][:, 1:].max() <= 1.05 * TOP_SPEED + 1e-9
    assert speeds[True] > 1.2 * speeds[False]


def test_robots_for_tests_come_from_events_that_training_never_used():
    train, test = (json.loads(p.read_text()) for p in (PROFILES, TEST_PROFILES))
    assert not set(train["fit_events"]) & set(test["check_events"])
    assert not set(test["check_events"]) & set(load("held_out"))
    a, b = humans().profiles, humans(tested=True).profiles
    assert not {tuple(r) for r in a.reshape(-1, 6)} & {tuple(r) for r in b.reshape(-1, 6)}


def test_final_seeds_are_new_and_logged(tmp_path, monkeypatch):
    spans = sorted(SEED_RANGES.values())
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:], strict=False))
    monkeypatch.setattr(config, "LEDGER", tmp_path / "uses.jsonl")
    config.open_seeds("held_out_v3", seeds_for("held_out_v3", HUMAN_MATCH, 3))
    assert json.loads((tmp_path / "uses.jsonl").read_text())["split"] == "held_out_v3"


def test_driver_trains_resumes_and_is_picked(tmp_path, monkeypatch):
    pytest.importorskip("mlx.core")
    from pwrdrive.learned_driving import human_train as ht

    if not (ht.V2 / "train" / "anneal" / "last.npz").exists():
        pytest.skip("needs version 2's training run")
    monkeypatch.setattr(ht, "SELECTION_OFFSET", 10_000)
    base = f"--out {tmp_path} --threads 2"
    tiny = "--unguarded --worlds 32 --horizon 4 --batch 64 --critic-warmup 0 --eval-episodes 2"
    for run, share in (("a", 1.0), ("control", 0.0)):
        argv = f"train --run {run} {base} {tiny} --human-share {share} --minutes 0.001".split()
        trainer = ht.HumanTrainer(ht.parse_args(argv))
        trainer.run()
        frozen = (trainer.env.role == Role.DEFENDER) & (trainer.env.brain > 0)
        assert frozen.any() != bool(share)
        assert (np.abs(trainer.env.state["prev"][frozen]).max(1) > 0).all()
        assert (trainer.played["lineup"] == HUMAN_MATCH).all() if share else True
        assert (trainer.env.state["lineup"] == HUMAN_MATCH).mean() == share
        k = trainer.meta["iteration"]
        assert k >= 1
        again = ht.HumanTrainer(ht.parse_args(argv))
        assert again.meta["iteration"] == k
    with np.load(ht.V2 / "driver.npz") as old, np.load(tmp_path / "a" / "last.npz") as new:
        assert 0 < np.abs(new["driver/pi/outw"] - old["pi/outw"]).max() < 0.1
    to = tmp_path / "driver.npz"
    ht.pick(ht.parse_args(f"pick --run a {base} --to {to} --episodes 2".split()))
    assert to.exists()
    with pytest.raises(SystemExit):
        ht.parse_args(["train", "--batch", "32768"])
