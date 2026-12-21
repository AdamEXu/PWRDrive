"""Version 5: partner contact along the centres' line, time-based rewards, structure touches,
trench targets, the inputs that see closed bumps and lanes, and jittered 2026 fields."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving import arena_policy as ap
from pwrdrive.learned_driving.arena import ArenaEnv
from pwrdrive.learned_driving.arena_config import (
    MAX_ROBOTS,
    ArenaConfig,
    ArenaReward,
    Lineup,
    arena_kernel_config,
)
from pwrdrive.learned_driving.config import Outcome
from pwrdrive.learned_driving.contact import CONTACT, collide, solve_contacts, square
from pwrdrive.learned_driving.eval_v5 import flags
from pwrdrive.learned_driving.field import LANE_CLEARANCE, REPO_ROOT, load_field
from pwrdrive.learned_driving.field_mix import jittered_game
from pwrdrive.learned_driving.geometry import body_cast, in_lane, keepout_cast, keepout_gap
from pwrdrive.learned_driving.human_config import game

FIELD_2026 = REPO_ROOT / "assets" / "field" / "rebuilt_2026_plan.toml"
FIELD_2025 = REPO_ROOT / "assets" / "field" / "reefscape_2025.toml"


def touching(xa, xb, va, vb, wa=0.0):
    x = np.array([xa, xb])
    y = np.zeros(2)
    vx, vy, w = np.array([va, vb]), np.zeros(2), np.array([wa, 0.0])
    V, H = np.zeros((2, 4, 2)), np.zeros((2, 4, 3))
    for i in range(2):
        square(x[i], y[i], 0.0, 0.45, V[i], H[i])
    cs = np.zeros(8, CONTACT)
    count = collide(V[0], H[0], 4, V[1], H[1], 4, 0, 1, cs, 0)
    solve_contacts(cs, count, 0.02, 0.5, x, y, vx, vy, w, np.full(2, 55.0), np.full(2, 6.0))
    return cs[:count]


def test_closing_is_along_the_centres_and_says_who_brought_it():
    c = touching(0.0, 0.905, 2.0, 0.0)[0]
    assert c["line"] == pytest.approx(2.0) and c["line_a"] == pytest.approx(2.0)
    assert c["line_b"] == 0.0
    c = touching(0.0, 0.905, 0.5, -1.5)[0]
    assert c["line"] == pytest.approx(2.0) and c["line_b"] == pytest.approx(1.5)
    spun = touching(0.0, 0.905, 0.0, 0.0, wa=6.0)
    assert np.abs(spun["line"]).max() < 1e-9
    assert spun["closing"].max() > 1.0


def kernel_config(**reward):
    return arena_kernel_config(
        ArenaConfig(reward=replace(ArenaReward(), **reward)), {"primary": (1,), "driver": (1,),
                                                               "defender": (1,)}
    )  # fmt: skip


def partner_touch(line_a, line_b, **reward):
    w = np.zeros(1, ak.WORLD)
    c = np.zeros(1, CONTACT)
    c["line_a"], c["line_b"], c["line"], c["jn"] = line_a, line_b, line_a + line_b, 1.0
    ak._partner_touch(w[0], kernel_config(**reward), c[0], 0, 1)
    return w[0]


def test_a_teammate_run_into_counts_for_the_one_that_ran():
    w = partner_touch(1.6, 0.0, team_hit=1.0, partner_hard=-4.0)
    assert w["partner_peak"][0] == w["partner_peak"][1] == pytest.approx(1.6)
    assert w["partner_own"][0] == pytest.approx(1.6) and w["partner_own"][1] < 0.01
    assert w["c_bump"][0] == pytest.approx(-4.0 - (1.6 - 0.25) ** 2)
    assert w["c_bump"][1] == 0.0
    assert partner_touch(0.6, 0.6)["partner_own"][0] == pytest.approx(1.2)


def test_trips_crash_on_hard_partner_contact_only_when_ours():
    e = np.zeros(3, ak.EPISODE)
    e["outcome"] = Outcome.ARRIVED
    e["partner_peak"][:, 0] = 1.5
    e["partner_own"][1, 0] = 1.5
    e["outcome"][2] = Outcome.HIT_STRUCTURE
    f = flags(e)
    assert f["crashed"].tolist() == [False, True, True]
    assert f["partner_any"].all()


def test_progress_in_seconds_pays_route_seconds_at_the_robots_top_speed():
    seeds = np.arange(32, dtype=np.uint64) + 2**31

    def run(**reward):
        cfg = ArenaConfig(reward=replace(ArenaReward(), **reward))
        env = ArenaEnv(32, cfg, split="validation", autoreset=False, threads=2)
        env.reset(seeds=seeds, lineups=Lineup.EMPTY)
        before = env.state["path"][:, 0].copy()
        a = np.zeros((32, MAX_ROBOTS, 3), np.float32)
        a[:, 0, 0] = 0.5
        _, r, *_ = env.step(a)
        return r[:, 0].copy(), before, env.state["path"][:, 0].copy(), env.state["max_speed"][:, 0]

    plain, *_ = run(progress=0.0, heading_progress=0.0)
    timed, before, after, vmax = run(progress=0.0, progress_s=4.0, heading_progress=0.0)
    np.testing.assert_allclose(timed - plain, 4.0 * (before - after) / vmax, atol=1e-4)


def test_touching_a_structure_costs_once_per_touch():
    seeds = np.arange(48, dtype=np.uint64) + 2**31

    def run(touch):
        cfg = ArenaConfig(reward=replace(ArenaReward(), touch=touch))
        env = ArenaEnv(48, cfg, split="validation", autoreset=False, threads=2)
        env.reset(seeds=seeds, lineups=Lineup.EMPTY)
        total = np.zeros(48)
        for _ in range(40):
            a = np.zeros((48, MAX_ROBOTS, 3), np.float32)
            a[:, 0, 0] = -0.3
            _, r, *_ = env.step(a)
            total += r[:, 0]
        return total, env.state["touches"][:, 0].copy()

    free, touches = run(0.0)
    paid, again = run(-1.5)
    np.testing.assert_array_equal(touches, again)
    assert touches.max() >= 1
    np.testing.assert_allclose(paid - free, -1.5 * touches, atol=1e-3)


def test_trench_targets_lie_on_a_lane_square_to_it():
    cfg = ArenaConfig(field_path=FIELD_2026, trench_targets=1.0)
    env = ArenaEnv(200, cfg, split="validation", autoreset=False, threads=2)
    env.reset(seeds=np.arange(200, dtype=np.uint64) + 2**31, lineups=Lineup.EMPTY)
    F, S = env.field.arrays, env.state
    for x, y, yaw in zip(S["tx"][:, 0], S["ty"][:, 0], S["tyaw"][:, 0], strict=True):
        b = F.lane
        near = (b[:, 0] - 1.01 <= x) & (x <= b[:, 2] + 1.01) & (b[:, 1] <= y) & (y <= b[:, 3])
        assert near.any()
        assert abs(math.sin(2 * yaw)) < 1e-9
        assert keepout_gap(F, x, y, yaw, S["half"][0, 0]) >= LANE_CLEARANCE - 0.006
    inside = [any(in_lane(F, k, x, y) for k in range(len(F.lane)))
              for x, y in zip(S["tx"][:, 0], S["ty"][:, 0], strict=True)]  # fmt: skip
    assert 0.2 < np.mean(inside) <= 1.0


def test_keepout_casts_see_closed_bumps_and_nothing_else():
    F = load_field(FIELD_2026).arrays
    x, y = 4.6, 1.0
    open_way = body_cast(F, 3.2, 2.5, 0.0, 0.46, 1.0, 0.0, 5.0)
    closed = keepout_cast(F, 3.2, 2.5, 0.0, 0.46, 1.0, 0.0, 5.0)
    assert closed == pytest.approx(4.0618 - 3.2 - 0.46, abs=1e-6) and open_way > closed
    assert keepout_cast(F, x, y, 0.0, 0.46, 0.0, 1.0, 5.0) == body_cast(
        F, x, y, 0.0, 0.46, 0.0, 1.0, 5.0
    )
    crossable = load_field(FIELD_2026, bump_mps=1.5).arrays
    assert keepout_cast(crossable, 3.2, 2.5, 0.0, 0.46, 1.0, 0.0, 5.0) == pytest.approx(open_way)
    G = load_field(FIELD_2025).arrays
    assert keepout_cast(G, 3.0, 3.0, 0.3, 0.46, 0.6, 0.8, 5.0) == body_cast(
        G, 3.0, 3.0, 0.3, 0.46, 0.6, 0.8, 5.0
    )


def test_the_lane_inputs_place_a_robot_in_a_trench():
    F = load_field(FIELD_2026).arrays
    b = F.lane[0]
    o = np.zeros(ak.ARENA_OBS_SIZE)
    mid = 0.5 * (b[1] + b[3])
    ak.write_lane(F, 4.6, mid, 0.0, o)
    lane = o[ak.OBS_LANE : ak.OBS_LANE + ak.LANE_SIZE]
    assert lane[0] == 1.0 and abs(lane[3]) < 1e-9 and abs(lane[4]) < 1.0 and lane[6] == 1.0
    ak.write_lane(F, 4.6, mid + 0.1, math.pi / 8, o)
    assert o[ak.OBS_LANE + 3] == pytest.approx(0.2) and abs(o[ak.OBS_LANE + 6]) < 1e-9
    ak.write_lane(F, 8.0, 4.0, 0.0, o)
    assert not o[ak.OBS_LANE : ak.OBS_LANE + ak.LANE_SIZE].any()


def test_v4_checkpoints_read_their_own_inputs_and_widened_nets_ignore_the_new_ones():
    rng = np.random.default_rng(1)
    env = ArenaEnv(16, ArenaConfig(field_path=FIELD_2026), threads=2)
    obs = env.reset(0, lineups=Lineup.MATCH)[:, 0]
    net = ap.init_net(rng, ap.V4_EGO_SIZE, ap.TRACK_FEATURES, 3, 1.0)
    mean, std = np.zeros(ap.V4_EGO_SIZE), np.ones(ap.V4_EGO_SIZE)
    before = ap.mean_action(np, net, mean, std, obs)
    wide = ap.add_casts(net, ap.V4_EGO_SIZE, ap.EGO_SIZE - ap.V4_EGO_SIZE)
    after = ap.mean_action(np, wide, np.zeros(ap.EGO_SIZE), np.ones(ap.EGO_SIZE), obs)
    np.testing.assert_allclose(after, before, atol=1e-5)
    keep = obs[:, ak.OBS_KEEPOUT : ak.OBS_KEEPOUT + ak.N_CASTS]
    casts = obs[:, ak.OBS_CAST : ak.OBS_CAST + ak.N_CASTS]
    assert (keep >= 0).all() and (keep <= casts + 1e-6).all()


def test_jittered_2026_fields_keep_their_bumps_and_trench_openings(tmp_path):
    for k in range(3):
        path = jittered_game("2026", np.random.default_rng(k), tmp_path, f"t{k}")
        F = load_field(game(path).field_path).arrays
        assert F.lane.shape[0] == 4 and F.zone_n.shape[0] == 4 and F.bump_mps == 0.0
        for b in F.lane:
            y = 0.5 * (b[1] + b[3])
            x = 0.5 * (b[4] + b[6])
            assert keepout_gap(F, x, y, 0.0, 0.457) >= LANE_CLEARANCE - 1e-6


def test_the_filter_cost_prices_commands_it_would_brake_and_being_off_square_in_a_lane():
    F = load_field(FIELD_2026).arrays
    K = kernel_config(margin=-1.0, square=-1.0)
    w = np.zeros(1, ak.WORLD)[0]
    w["x"][0], w["y"][0], w["half"][0], w["max_speed"][0] = 8.0, 4.0, 0.457, 4.0
    w["plant"][0, 2] = 6.0
    assert ak._filter_cost(w, F, K, 0, -1.0, 0.0) == 0.0
    w["vx"][0] = -3.0
    assert ak._filter_cost(w, F, K, 0, -1.0, 0.0) < -0.5
    assert ak._filter_cost(w, F, K, 0, 0.0, 1.0) == 0.0
    assert ak._filter_cost(w, F, K, 0, -0.04, 0.0) == 0.0
    b = F.lane[0]
    w["x"][0], w["y"][0] = 4.6, 0.5 * (b[1] + b[3])
    assert ak._filter_cost(w, F, K, 0, 0.0, 0.0) == 0.0
    w["yaw"][0] = math.radians(20.0)
    assert ak._filter_cost(w, F, K, 0, 0.0, 0.0) == pytest.approx(-math.radians(15.0))
