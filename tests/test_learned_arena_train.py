"""Version 2's networks and its self-play trainer."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pwrdrive.learned_driving import arena_policy as ap
from pwrdrive.learned_driving import policy as v1
from pwrdrive.learned_driving.arena import ArenaEnv
from pwrdrive.learned_driving.arena_config import ArenaConfig, Lineup
from pwrdrive.learned_driving.arena_eval import evaluate, fixed_delay, run_worlds
from pwrdrive.learned_driving.config import Scenario, seeds_for


def drive(steps=10, n=64, lineup=Lineup.MATCH):
    env = ArenaEnv(n, ArenaConfig(), threads=2)
    obs = env.reset(0, lineups=lineup)
    memory = v1.Memory(n)
    rng = np.random.default_rng(0)
    for _ in range(steps):
        recalled, _ = memory(obs[:, 0])
        here = obs.copy()
        actions = rng.uniform(-0.6, 0.6, (*env.brain.shape, 3)).astype(np.float32)
        obs, *_ = env.step(actions)
    return env, here, recalled


def test_ego_starts_with_what_version_one_remembered():
    _, obs, recalled = drive()
    ego, tracks = ap.features(np, obs[:, 0])
    np.testing.assert_allclose(ego[:, : v1.EGO_SIZE], recalled, atol=1e-6)
    assert ego.shape[1] == ap.EGO_SIZE and tracks.shape[2] == ap.TRACK_FEATURES
    used = np.r_[ap.EGO_COLUMNS, v1.OBS_OTHERS : v1.OBS_SIZE, ap.OBS_TRACKS : ap.ARENA_OBS_SIZE]
    np.testing.assert_array_equal(np.sort(used), np.arange(ap.ARENA_OBS_SIZE))


def test_encounter_matches_version_one():
    x, y, vx, vy = np.random.default_rng(1).normal(0, 2, (4, 500))
    np.testing.assert_allclose(
        ap.encounter(np, x, y, vx, vy), v1.encounter(x, y, vx, vy), atol=1e-6
    )


def test_widened_network_acts_like_the_old_one():
    rng = np.random.default_rng(2)
    old = v1.init_net(rng, v1.EGO_SIZE, v1.OTHER_SIZE, 3, 1.0)
    _, obs, _ = drive()
    ego, tracks = ap.features(np, obs[:, 0])
    before = v1.forward(np, old, ego[:, : v1.EGO_SIZE], tracks[..., : v1.OTHER_SIZE])
    after = v1.forward(np, ap.widen(old, rng), ego, tracks)
    np.testing.assert_allclose(after, before, atol=1e-5)


def test_checkpoints_run_by_path_on_chosen_seeds_and_delays(tmp_path):
    rng = np.random.default_rng(3)
    net = ap.init_net(rng, ap.EGO_SIZE, ap.TRACK_FEATURES, 3, 0.1)
    path = tmp_path / "p.npz"
    stats = {"norm/mean": np.zeros(200, np.float32), "norm/std": np.ones(200, np.float32)}
    np.savez(path, **{f"pi/{k}": w for k, w in net.items()}, **stats)
    config = fixed_delay(140)
    assert config.randomization.command_delay == (7, 7)
    kw = {"config": config, "opponents": [str(path)], "threads": 2}
    got = evaluate(str(path), episodes=3, skip=5, lineups=[Lineup.DUEL], **kw)["duel"]
    e = run_worlds(str(path), Lineup.DUEL, seeds_for("validation", Lineup.DUEL, 8)[5:], **kw)
    assert got["return_mean"] == pytest.approx(e["ret"][:, 0].mean())


def test_advantages_stop_at_the_right_places():
    pytest.importorskip("mlx.core")
    from pwrdrive.learned_driving.arena_train import advantages

    reward = np.array([[1.0], [2.0], [3.0], [4.0]], np.float32)
    value = np.array([[0.5], [0.5], [0.5], [0.5], [10.0]], np.float32)
    end, cut, boot = np.zeros((4, 1), bool), np.zeros((4, 1), bool), np.zeros((4, 1))
    end[1] = cut[2] = True
    boot[2] = 7.0
    adv = advantages(reward, value, end, cut, boot, 0.9, 1.0)[:, 0] + 0.5
    np.testing.assert_allclose(adv, [1 + 0.9 * 2, 2, 3 + 0.9 * 7, 4 + 0.9 * 10], atol=1e-6)


def test_self_play_trains_resumes_and_selects_off_the_reported_seeds(tmp_path, monkeypatch):
    pytest.importorskip("mlx.core")
    from pwrdrive.learned_driving import arena_train as at

    assert seeds_for("validation", Scenario.EMPTY, 2000).max() < (
        seeds_for("validation", Scenario.EMPTY, 1)[0] + at.SELECTION_OFFSET
    )
    monkeypatch.setattr(at, "RUNS", tmp_path)
    rng = np.random.default_rng(0)
    old = v1.init_net(rng, v1.EGO_SIZE, v1.OTHER_SIZE, 3, 0.01)
    start = tmp_path / "v1.npz"
    np.savez(
        start,
        **{f"pi/{k}": w for k, w in old.items()},
        **{"norm/mean": np.zeros(80, np.float32), "norm/std": np.ones(80, np.float32)},
    )
    argv = (
        f"--run t --start {start} --minutes 0 --worlds 48 --horizon 6 --driver-batch 128 "
        "--defender-batch 32 --critic-warmup 1 --eval-episodes 2 --threads 2"
    )
    at.Trainer(at.parse_args(argv.split())).run()
    first = at.Trainer(at.parse_args(argv.split()))
    assert first.meta["iteration"] == 1
    frozen = np.load(tmp_path / "t" / "snapshots" / "driver_00000.npz")
    for k, w in first.learners["driver"].params["pi"].items():
        np.testing.assert_array_equal(np.array(w), frozen[f"pi/{k}"])
    first.run()
    with np.load(tmp_path / "t" / "last.npz") as f:
        assert json.loads(str(f["meta"]))["iteration"] == 2
        assert np.abs(f["driver/pi/outw"] - frozen["pi/outw"]).max() > 0
        assert np.abs(f["defender/pi/outw"] - f["driver/pi/outw"]).max() > 0
        stored = f["driver/pi/t0w"]
    policy = ap.ArenaPolicy(tmp_path / "t" / "snapshots" / "driver_00002.npz")
    np.testing.assert_array_equal(policy.net["t0w"], stored)
    _, obs, _ = drive(4, 16)
    on_gpu = at.Frozen.load(tmp_path / "t" / "snapshots" / "driver_00002.npz")
    active = np.arange(16) % 3 > 0
    np.testing.assert_allclose(
        policy.act(obs[:, 0], active), on_gpu.act(obs[:, 0], active), atol=1e-4
    )

    branching = f"--init {tmp_path}/t/last.npz --restart defender --freeze driver"
    branch = at.Trainer(at.parse_args(f"{argv} --run b {branching}".split()))
    untrained = np.array(branch.learners["defender"].params["pi"]["t0w"])
    assert np.abs(untrained - stored).max() > 0.01
    driver_pool = list(branch.meta["pool"]["driver"])
    branch.run()
    assert branch.meta["pool"]["driver"] == driver_pool
    assert len(branch.meta["pool"]["defender"]) == 2
    again = at.Trainer(at.parse_args(f"{argv} --run b --restart defender".split()))
    np.testing.assert_array_equal(np.array(again.learners["driver"].params["pi"]["t0w"]), stored)
    assert np.abs(np.array(again.learners["defender"].params["pi"]["t0w"]) - untrained).max() < 0.01

    mixing = f"--init {tmp_path}/t/last.npz --defender-init {tmp_path}/b/last.npz"
    mixed = at.Trainer(at.parse_args(f"{argv} --run m {mixing}".split()))
    for r, learner in (("driver", first), ("defender", again)):
        np.testing.assert_array_equal(
            np.array(mixed.learners[r].params["pi"]["t0w"]),
            np.array(learner.learners[r].params["pi"]["t0w"]),
        )
