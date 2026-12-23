"""Version 6: routes with a passage closed, the passage on the route and who holds it, the route
with that wait priced in, robots loitering in passages, starts near the target, the reversal
cost and the arrival bonus for time left."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving import arena_policy as ap
from pwrdrive.learned_driving.arena import ArenaEnv
from pwrdrive.learned_driving.arena_config import (
    HUMAN_MATCH,
    MAX_ROBOTS,
    ArenaConfig,
    ArenaReward,
    Lineup,
    arena_kernel_config,
)
from pwrdrive.learned_driving.config import Outcome
from pwrdrive.learned_driving.field import REPO_ROOT, load_field
from pwrdrive.learned_driving.geometry import route, route_shut, route_table, route_table_shut
from pwrdrive.learned_driving.human_config import game

FIELD_2026 = REPO_ROOT / "assets" / "field" / "rebuilt_2026_plan.toml"
FIELD_2025 = REPO_ROOT / "assets" / "field" / "reefscape_2025.toml"
SEEDS = np.arange(400, dtype=np.uint64) + 2**31


def kernel_config(**reward):
    brains = {"primary": (1,), "driver": (1,), "defender": (1,)}
    return arena_kernel_config(ArenaConfig(reward=replace(ArenaReward(), **reward)), brains)


def polyline(F, table, shut, x, y, gx, gy):
    pts = [(x, y)]
    for _ in range(12):
        _, x, y = route_shut(F, shut, table, x, y, gx, gy)
        pts.append((x, y))
        if (x, y) == (gx, gy):
            break
    return np.array(pts)


def test_a_closed_passage_is_routed_round_by_the_other_trench():
    F = load_field(FIELD_2026).arrays
    assert F.nav_shut.shape == (4, *F.nav_d.shape)
    assert load_field(FIELD_2025).arrays.nav_shut.shape[0] == 0
    start, goal = (2.5, 0.64), (7.0, 0.64)
    table = np.empty(64)
    route_table(F, *goal, table)
    open_cost = route(F, table, *start, *goal)[0]
    k, ahead, sign = ak.route_lane(F, table, *start, *route(F, table, *start, *goal)[1:], *goal)
    assert k == 0 and sign == 1.0 and ahead == pytest.approx(4.0287 - 2.5, abs=0.15)
    route_table_shut(F, 0, *goal, table)
    shut_cost = route_shut(F, 0, table, *start, *goal)[0]
    pts = polyline(F, table, 0, *start, *goal)
    assert shut_cost > open_cost + 8.0
    assert pts[:, 1].max() > 7.0
    _, wx, wy = route_shut(F, 0, table, *start, *goal)
    assert ak.route_lane(F, table, *start, wx, wy, *goal)[0] in (-1, 1)


def holder_world(still_s, vx=0.0):
    F = load_field(FIELD_2026).arrays
    w = np.zeros(1, ak.WORLD)[0]
    w["n"] = 2
    w["team"][1] = 1
    w["x"][0], w["y"][0], w["max_speed"][0], w["half"][0] = 2.5, 0.64, 4.0, 0.457
    w["tx"][0], w["ty"][0] = 7.0, 0.64
    route_table(F, 7.0, 0.64, w["table"][0])
    w["path"][0], w["wx"][0], w["wy"][0] = route(F, w["table"][0], 2.5, 0.64, 7.0, 0.64)
    w["track"][0, 1, :2] = 4.6, 0.64
    w["track"][0, 1, 2] = vx
    w["still"][0, 1] = still_s
    o = np.zeros(ak.ARENA_OBS_SIZE)
    ux, uy, _ = ak._unit(w["wx"][0] - 2.5, w["wy"][0] - 0.64)
    ak.write_route(w, F, 0, o, w["path"][0], w["wx"][0], w["wy"][0], ux, uy, False)
    return w, o[ak.OBS_ROUTE : ak.OBS_ROUTE + ak.ROUTE_SIZE]


def test_the_priced_route_goes_round_a_passage_held_long_enough():
    w, o = holder_world(0.0)
    assert o[0] == 1.0 and o[2] == 1.0 and o[6] == 1.0
    assert o[7] * ak.WAIT_SCALE == pytest.approx(ak.WAIT_STILL_S)
    assert o[8] == 0.0 and w["palt"][0] == 0 and w["ppath"][0] == w["path"][0]
    w, o = holder_world(8.0)
    assert o[8] == 1.0 and w["palt"][0] == 1 and w["plane"][0] == 1
    assert w["ppath"][0] > w["path"][0] + 8.0 and o[10] > 0.5
    w, o = holder_world(0.0, vx=2.0)
    assert o[2] == 1.0 and o[4] == pytest.approx(0.5) and o[8] == 0.0
    assert o[7] * ak.WAIT_SCALE < 1.0


def test_loiterers_stand_in_or_at_the_passage_on_the_route():
    g = game("2026")
    cfg = ArenaConfig(field_path=g.field_path, human_game="2026", lane_loiter=1.0)
    env = ArenaEnv(len(SEEDS), cfg, split="validation", autoreset=False, threads=2)
    env.reset(seeds=SEEDS, lineups=HUMAN_MATCH)
    S, F = env.state, env.field.arrays
    put = np.flatnonzero(S["loiterer"] > 0)
    assert 0.4 < len(put) / len(SEEDS) < 0.9
    a = np.zeros((len(SEEDS), MAX_ROBOTS, 3), np.float32)
    start = np.stack((S["x"], S["y"]), -1).copy()
    for _ in range(5):
        env.step(a)
    for i in put:
        j = S["loiterer"][i]
        b = F.lane
        x, y = start[i, j]
        along = (b[:, 4] - 2.0 <= x) & (x <= b[:, 6] + 2.0)
        assert (along & (b[:, 5] - 0.4 <= y) & (y <= b[:, 7] + 0.4)).any()
        if S["loiter"][i, j] > S["tick"][i]:
            assert np.hypot(*(np.array([S["x"][i, j], S["y"][i, j]]) - start[i, j])) < 0.05


def test_near_starts_begin_under_way_close_to_the_target():
    cfg = ArenaConfig(field_path=FIELD_2026, near_start=1.0)
    env = ArenaEnv(len(SEEDS), cfg, split="validation", autoreset=False, threads=2)
    env.reset(seeds=SEEDS, lineups=Lineup.EMPTY)
    S = env.state
    d = np.hypot(S["x"][:, 0] - S["tx"][:, 0], S["y"][:, 0] - S["ty"][:, 0])
    assert ((d >= 0.5 - 1e-9) & (d <= 2.0 + 1e-9)).mean() > 0.95
    assert (np.hypot(S["vx"][:, 0], S["vy"][:, 0]) > 0.3).mean() > 0.5
    np.testing.assert_allclose(S["x0"][:, 0], S["x"][:, 0])


def test_falling_back_costs_once_past_the_dead_band_and_not_while_pushed():
    K = kernel_config(reverse=-1.0, reverse_dead=0.5)
    w = np.zeros(1, ak.WORLD)[0]
    costs = [ak._reversal(w, K, 0, d, False) for d in (0.3, 0.4, 0.5)]
    assert costs == pytest.approx([0.0, -0.2, -0.5])
    assert ak._reversal(w, K, 0, -0.6, False) == 0.0
    assert ak._reversal(w, K, 0, 0.3, False) == 0.0
    assert ak._reversal(w, K, 0, -2.0, False) == 0.0 and w["back"][0] == 0.0
    assert ak._reversal(w, K, 0, 0.7, True) == 0.0
    assert ak._reversal(w, K, 0, 0.2, False) == pytest.approx(-0.2)
    assert w["back_max"][0] == pytest.approx(1.2)


def test_an_arrival_pays_more_the_more_time_is_left():
    seeds = SEEDS[:16]

    def run(left):
        cfg = ArenaConfig(reward=replace(ArenaReward(), arrive_left=left))
        env = ArenaEnv(16, cfg, split="validation", autoreset=False, threads=2)
        env.reset(seeds=seeds, lineups=Lineup.EMPTY)
        S = env.state
        S["x"][:, 0], S["y"][:, 0], S["yaw"][:, 0] = S["tx"][:, 0], S["ty"][:, 0], S["tyaw"][:, 0]
        S["vx"][:, 0] = S["vy"][:, 0] = S["w"][:, 0] = 0.0
        S["q_cmd"][:, 0] = 0.0
        _, r, *_ = env.step(np.zeros((16, MAX_ROBOTS, 3), np.float32))
        assert (S["outcome"] == Outcome.ARRIVED).all()
        return r[:, 0].copy(), S["tick"].copy()

    plain, _ = run(0.0)
    paid, ticks = run(10.0)
    np.testing.assert_allclose(paid - plain, 10.0 * (1.0 - ticks / 750), atol=1e-4)


def test_v5_checkpoints_read_their_own_inputs_and_widened_nets_ignore_the_new_ones():
    rng = np.random.default_rng(2)
    env = ArenaEnv(16, ArenaConfig(field_path=FIELD_2026, lane_loiter=1.0), threads=2)
    obs = env.reset(0, lineups=Lineup.MATCH)[:, 0]
    assert ap.EGO_SIZE == ap.V5_EGO_SIZE + ak.ROUTE_SIZE
    net = ap.init_net(rng, ap.V5_EGO_SIZE, ap.TRACK_FEATURES, 3, 1.0)
    mean, std = np.zeros(ap.V5_EGO_SIZE), np.ones(ap.V5_EGO_SIZE)
    before = ap.mean_action(np, net, mean, std, obs)
    wide = ap.add_casts(net, ap.V5_EGO_SIZE, ap.EGO_SIZE - ap.V5_EGO_SIZE)
    after = ap.mean_action(np, wide, np.zeros(ap.EGO_SIZE), np.ones(ap.EGO_SIZE), obs)
    np.testing.assert_allclose(after, before, atol=1e-5)


def test_the_filter_cost_prices_braking_short_of_a_closed_bump_at_the_light_margins():
    F = load_field(FIELD_2026).arrays
    K = kernel_config(margin=-1.0)
    w = np.zeros(1, ak.WORLD)[0]
    w["half"][0], w["max_speed"][0], w["plant"][0, 2] = 0.457, 4.0, 6.0
    w["x"][0], w["y"][0] = 4.0287 - 0.457 - 0.02, 2.5
    assert ak._filter_cost(w, F, K, 0, 0.0, 1.0) == 0.0
    assert ak._filter_cost(w, F, K, 0, 0.3, 0.0) < 0.0
    assert math.isclose(ak.FILTER_MARGIN, 0.03) and ak.FILTER_HEADWAY == 0.0


def test_a_third_of_the_worlds_have_no_contact_friction():
    from pwrdrive.learned_driving.arena import ArenaEnv
    from pwrdrive.learned_driving.train_v6 import mixed

    env = ArenaEnv(3000, mixed("2026"), threads=2)
    env.reset(11)
    f = env.state["friction"]
    assert (f == 0.0).mean() == pytest.approx(1 / 3, abs=0.04)
    assert f.min() == 0.0 and 0.58 < f.max() <= 0.6
    assert np.median(f[f > 0.0]) == pytest.approx(0.3, abs=0.03)
