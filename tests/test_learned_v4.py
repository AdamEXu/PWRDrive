"""Version 4: bumper casts, hand-over starts, the switching cost, 2026 field mixes and its test."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving import arena_policy as ap
from pwrdrive.learned_driving.arena import ArenaEnv
from pwrdrive.learned_driving.arena_config import MAX_ROBOTS, ArenaConfig, ArenaReward, Lineup
from pwrdrive.learned_driving.config import Outcome
from pwrdrive.learned_driving.eval_2026 import rms_disagreement, stats
from pwrdrive.learned_driving.field import REPO_ROOT, load_field
from pwrdrive.learned_driving.field_mix import FieldMix, jittered_game, part
from pwrdrive.learned_driving.geometry import (
    _free,
    body_cast,
    push_to_free,
    ray_distance,
    structure_gap,
)
from pwrdrive.learned_driving.human_config import game

FIELD_2026 = REPO_ROOT / "assets" / "field" / "rebuilt_2026_plan.toml"


def slide(F, x, y, yaw, half, ux, uy, reach=5.0):
    t = 0.0
    while t < reach and structure_gap(F, x + t * ux, y + t * uy, yaw, half) >= 0.0:
        t += 0.002
    return min(t, reach)


def test_body_cast_is_how_far_the_bumper_slides():
    F = load_field(FIELD_2026).arrays
    rng = np.random.default_rng(0)
    checked = 0
    while checked < 300:
        x, y = rng.uniform(0, F.length), rng.uniform(0, F.width)
        yaw, half, a = rng.uniform(-3.2, 3.2), rng.uniform(0.3, 0.5), rng.uniform(-3.2, 3.2)
        if structure_gap(F, x, y, yaw, half) < 0:
            continue
        got = body_cast(F, x, y, yaw, half, math.cos(a), math.sin(a), 5.0)
        assert got == pytest.approx(slide(F, x, y, yaw, half, math.cos(a), math.sin(a)), abs=0.01)
        checked += 1


def test_casts_see_a_trench_leg_end_that_the_centre_ray_misses():
    F = load_field(FIELD_2026).arrays
    x, y = 7.0, 1.1
    assert ray_distance(F, x, y, -1.0, 0.0, 5.0) == 5.0
    assert body_cast(F, x, y, 0.0, 0.48, -1.0, 0.0, 5.0) == pytest.approx(7.0 - 5.2225 - 0.48)


def test_v3_checkpoints_read_their_own_inputs_and_widened_nets_ignore_the_casts():
    rng = np.random.default_rng(1)
    env = ArenaEnv(16, ArenaConfig(), threads=2)
    obs = env.reset(0, lineups=Lineup.MATCH)[:, 0]
    net = ap.init_net(rng, ap.V3_EGO_SIZE, ap.TRACK_FEATURES, 3, 1.0)
    mean, std = np.zeros(ap.V3_EGO_SIZE), np.ones(ap.V3_EGO_SIZE)
    before = ap.mean_action(np, net, mean, std, obs)
    wide = ap.add_casts(net, ap.V3_EGO_SIZE, ap.EGO_SIZE - ap.V3_EGO_SIZE)
    after = ap.mean_action(np, wide, np.zeros(ap.EGO_SIZE), np.ones(ap.EGO_SIZE), obs)
    np.testing.assert_allclose(after, before, atol=1e-5)
    casts = obs[:, ak.OBS_CAST : ak.OBS_CAST + ak.N_CASTS]
    assert (casts >= 0).all() and (casts <= 1).all() and (casts < 1).any()


def test_a_hand_over_starts_under_way_and_can_still_stop():
    seeds = np.arange(200, dtype=np.uint64)
    plain = ArenaEnv(200, ArenaConfig(), threads=2)
    plain.reset(seeds=seeds, lineups=Lineup.EMPTY)
    still = ArenaEnv(200, ArenaConfig(moving_start=0.0), threads=2)
    still.reset(seeds=seeds, lineups=Lineup.EMPTY)
    np.testing.assert_array_equal(plain.state["x"], still.state["x"])
    env = ArenaEnv(200, ArenaConfig(moving_start=1.0), threads=2)
    env.reset(seeds=seeds, lineups=Lineup.EMPTY)
    S, F = env.state, env.field.arrays
    speed = np.hypot(S["vx"][:, 0], S["vy"][:, 0])
    assert (speed > 0.3).mean() > 0.8
    for q in np.flatnonzero(speed > 0.3):
        ux, uy = S["vx"][q, 0] / speed[q], S["vy"][q, 0] / speed[q]
        room = body_cast(F, S["x"][q, 0], S["y"][q, 0], S["yaw"][q, 0], S["half"][q, 0], ux, uy, 5)
        assert speed[q] ** 2 / (2 * S["plant"][q, 0, 2]) <= room - 0.2 + 1e-6
        assert S["q_cmd"][q, 0, 0, 0] == pytest.approx(S["vx"][q, 0])


def test_turning_away_from_an_open_command_costs_and_keeping_it_does_not():
    seeds = np.arange(64, dtype=np.uint64)

    def rewards(switch, flip):
        cfg = ArenaConfig(reward=replace(ArenaReward(), switch=switch))
        env = ArenaEnv(64, cfg, split="validation", autoreset=False, threads=2)
        env.reset(seeds=seeds + 2**31, lineups=Lineup.EMPTY)
        out = []
        for t in range(4):
            a = np.zeros((64, MAX_ROBOTS, 3), np.float32)
            a[:, 0, 0] = 0.3 if not flip or t % 2 == 0 else -0.3
            _, r, *_ = env.step(a)
            out.append(r[:, 0].copy())
        return np.array(out)

    np.testing.assert_array_equal(rewards(-1.0, False), rewards(0.0, False))
    cost = rewards(-1.0, True) - rewards(0.0, True)
    assert (cost <= 1e-9).all() and (cost < -0.1).any()


def test_a_point_in_a_trench_opening_is_pushed_somewhere_routable():
    F = load_field(FIELD_2026, half=None, zones=False).arrays
    x, y = push_to_free(F, 4.6, 0.6, F.route_radius)
    assert _free(F, x, y, F.route_radius)
    assert math.hypot(x - 4.6, y - 0.6) < 2.0
    lanes = load_field(FIELD_2026).arrays
    assert push_to_free(lanes, 4.6, 0.6, lanes.route_radius) == pytest.approx((4.6, 0.6))


def test_jittered_fields_move_structures_a_little_and_play_like_2026(tmp_path):
    rng = np.random.default_rng(2)
    path = jittered_game("2026", rng, tmp_path, "t")
    a, b = game("2026").field.arrays, game(path).field.arrays
    assert a.poly_v.shape == b.poly_v.shape
    moved = np.abs(a.poly_v - b.poly_v).max()
    assert 0.0 < moved < 0.5
    cfg = ArenaConfig(human_share=1.0, moving_start=0.5)
    mix = FieldMix([part("2026", 8, cfg, 2, None), part(path, 4, cfg, 2, None)])
    obs = mix.reset(1)
    assert obs.shape[0] == 12
    actions = np.zeros((12, MAX_ROBOTS, 3), np.float32)
    for _ in range(3):
        obs, reward, term, trunc, info = mix.step(actions)
    assert np.isfinite(reward).all() and np.abs(reward).max() < 100
    assert info["final_obs"].shape == obs.shape


def test_disagreement_ignores_own_motion_and_measures_a_changed_plan():
    t = np.arange(16)[:, None] * 0.2
    old = np.hstack([t * 2.0, 0 * t])
    same = np.hstack([0.1 * 2.0 + t * 2.0, 0 * t]) + 0.05
    assert rms_disagreement(old, same, 0.1, 0.2) == pytest.approx(0.0, abs=1e-9)
    bent = same + np.hstack([0 * t, t])
    assert rms_disagreement(old, bent, 0.1, 0.2) > 0.5


def test_a_foul_counts_as_a_crash_and_contact_does_not():
    e = np.zeros(4, ak.EPISODE)
    e["outcome"] = Outcome.ARRIVED
    e["tick"] = 100
    e["team"][:, 1:] = 1
    e["outcome"][0] = Outcome.HIT_STRUCTURE
    e["fouls"][1, 0] = 1
    e["contact_s"][2, 0] = 2.0
    e["bumps"][2, 0, 2] = 1
    e["partner_peak"][2, 0] = 0.4
    e["partner_peak"][3, 0] = e["partner_own"][3, 0] = 1.5
    s = stats(e)
    assert s["crashed"] == 0.75 and s["structure"] == 0.25 and s["needless"] == 0.25
    assert s["partner_light"] == 0.25 and s["partner_hard"] == s["partner_hard_own"] == 0.25
