"""Human-like robots: game files, defence rules, full matches, and their place in the arena."""

from __future__ import annotations

import json
import tomllib
from dataclasses import replace

import numpy as np
import pytest

from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving import human_kernel as hk
from pwrdrive.learned_driving.arena import ArenaEnv
from pwrdrive.learned_driving.arena_config import (
    HUMAN_MATCH,
    MAX_ROBOTS,
    ArenaConfig,
    Behaviour,
    arena_kernel_config,
)
from pwrdrive.learned_driving.geometry import robot_gap, structure_gap
from pwrdrive.learned_driving.human_config import (
    AT,
    KINDS,
    PEOPLE,
    PLAY,
    PROFILE_COLUMNS,
    PROFILES,
    WHO,
    HumanConfig,
    flat,
    game,
    human_arrays,
)
from pwrdrive.learned_driving.human_data.clean import load_tracks
from pwrdrive.learned_driving.human_data.segments import label, match_of
from pwrdrive.learned_driving.human_data.split import load
from pwrdrive.learned_driving.human_data.stats import measure
from pwrdrive.learned_driving.human_fit import BY_GAME, SHARED
from pwrdrive.learned_driving.human_rules import close, count, forbidden
from pwrdrive.learned_driving.human_sim import BRAINS, HUMAN, play, write

GAMES = ("2022", "2023", "2024", "2025")


@pytest.fixture(scope="module")
def matches():
    return {name: play(name, 12, 4, threads=4) for name in GAMES}


# --- game files -----------------------------------------------------------------------


@pytest.mark.parametrize("name", GAMES)
def test_places_lie_on_the_field_and_rules_are_complete(name):
    g = game(name)
    F = g.field.arrays
    assert (g.places[:, 1] < g.places[:, 3]).all() and (g.places[:, 2] < g.places[:, 4]).all()
    assert g.places[:, [1, 2]].min() >= 0
    assert g.places[:, 3].max() <= F.length and g.places[:, 4].max() <= F.width
    assert set(g.places[:, 0]) == set(range(len(KINDS)))
    assert g.rules.pin[0] == (3.0 if name == "2025" else 5.0)
    assert len(g.rules.zones) == len(g.rules.names) >= 2


def test_settings_survive_flattening():
    cfg = HumanConfig()
    values = flat(cfg)
    assert values[AT["obey"]] == cfg.obey[0] and values[AT["obey"] + 1] == cfg.obey[1]
    assert values[AT["turn_speed"] + 1] == cfg.turn_speed[1]


def test_profiles_come_from_development_events_only():
    stored = json.loads(PROFILES.read_text())
    used = set(stored["fit_events"])
    assert used <= set(load("development"))
    assert not used & set(load("held_out"))
    assert tuple(stored["columns"]) == PROFILE_COLUMNS


def test_tuned_habits_are_complete():
    people = tomllib.loads(PEOPLE.read_text())
    assert set(people) == set(SHARED)
    for name in GAMES:
        own = tomllib.loads((PLAY / f"{name}.toml").read_text())["habits"]
        assert set(own) == set(BY_GAME)


# --- rules ----------------------------------------------------------------------------


@hk.njit
def _may(S, F, K, j, i):
    return not hk.must_not_touch(S[0], F, K, j, i, 0.0)


def placed(name, *spots, left=100.0):
    """A world with robots at `spots`, (x, y) by slot; 0-2 are red."""
    g = game(name)
    K = arena_kernel_config(ArenaConfig(field_path=g.field_path), BRAINS, human_arrays(g))
    S = np.zeros(1, ak.WORLD)
    w = S[0]
    w["n"], w["team"][3:], w["team"][:3], w["half"][:] = MAX_ROBOTS, 0, 1, 0.45
    w["x"][:], w["y"][:] = 8.0, 4.0
    w["tick"], w["ends"] = 0, round(left / 0.02)
    for slot, (x, y) in spots:
        w["x"][slot], w["y"][slot] = x, y
    return S, g.field.arrays, K


def test_contact_is_judged_by_each_games_own_rule():
    red, blue = 0, 3
    # 2023: whoever is in the opponents' community must not touch, the owner may.
    world = placed("2023", (red, (2.0, 3.0)), (blue, (2.0, 2.0)))
    assert not _may(*world, red, blue) and _may(*world, blue, red)
    # 2024: near the amp nobody may touch the owner, wherever the other one stands.
    world = placed("2024", (red, (3.0, 6.5)), (blue, (2.0, 7.6)))
    assert not _may(*world, red, blue) and _may(*world, blue, red)
    # 2025: a robot at its reef is protected, on open carpet it is not.
    world = placed("2025", (red, (3.0, 2.0)), (blue, (3.2, 3.0)))
    assert not _may(*world, red, blue)
    world = placed("2025", (red, (1.5, 3.0)), (blue, (1.5, 4.0)))
    assert _may(*world, red, blue)


def test_some_rules_only_hold_at_the_end():
    spots = ((0, (2.0, 4.5)), (3, (2.0, 6.5)))
    assert _may(*placed("2022", *spots, left=60.0), 0, 3)
    assert not _may(*placed("2022", *spots, left=25.0), 0, 3)


@hk.njit
def _crossing(S, F, K, j):
    return hk.may_cross(S[0], F, K, j)


def test_only_one_defender_at_a_time_in_2025():
    assert _crossing(*placed("2025"), 1)
    S, F, K = placed("2025", (0, (5.0, 1.5)))
    S[0]["tx"][0], S[0]["ty"][0] = 5.0, 1.5
    assert not _crossing(S, F, K, 1) and _crossing(S, F, K, 0)


def test_zone_kinds_in_tracks_match_the_kernel():
    g = game("2024")
    m = match_like("2024", red=(3.0, 6.5), blue=(2.0, 7.6))
    barred, by_zone = forbidden(m, g)
    z = g.rules.names.index("amp zone")
    assert WHO[int(g.rules.zones[z, 0])] == "either"
    assert by_zone[z, 0, 0, 500] and barred[0, 0, 500]
    assert not barred[1, 1, 500]


def match_like(name, red, blue):
    from pwrdrive.learned_driving.human_data.fields import season
    from pwrdrive.learned_driving.human_data.segments import Match

    pos = np.full((6, 1531, 2), 0.0)
    pos[:] = (8.0, 4.0)
    pos[0], pos[3] = red, blue
    known = np.ones((6, 1531), bool)
    return Match(season(int(name)), pos, np.zeros_like(pos), known, np.ones(6, bool))


def test_obeying_robots_stay_away_from_protected_places_more():
    g = game("2023")
    seen = []
    for share in (0.0, 1.0):
        played = play("2023", 24, 9, habits=replace(g.habits, obey=(share, share)), threads=4)
        total = 0
        for pose in played["pose"][..., :2]:
            m = match_like("2023", (0, 0), (0, 0))
            m.pos = pose
            total += count(close(m) & forbidden(m, g)[0])[1]
        seen.append(total)
    assert seen[1] < 0.6 * seen[0]


def test_a_robot_that_obeys_plans_around_the_opponents_zones():
    g = game("2024")
    blue, red, careless, late_blue, _ = (g.ways.grown_h[k] for k in range(5))

    def inside(planes, x, y):
        sides = zip(planes, g.ways.grown_n[0], strict=True)
        return any((h[:n, :2] @ (x, y) < h[:n, 2]).all() for h, n in sides)

    length = g.field.arrays.length
    amp, stage = (2.2, 7.5), (4.6, 4.1)
    assert inside(red, *amp) and not inside(blue, *amp) and not inside(careless, *amp)
    assert inside(blue, length - amp[0], amp[1])
    assert not inside(blue, length - stage[0], stage[1])
    assert inside(late_blue, length - stage[0], stage[1])


# --- full matches ---------------------------------------------------------------------


def test_the_same_seed_plays_the_same_matches_on_any_thread_count(matches):
    again = play("2023", 12, 4, threads=1)
    np.testing.assert_array_equal(again["pose"], matches["2023"]["pose"])
    assert (play("2023", 12, 5, threads=4)["pose"] != again["pose"]).any()


@pytest.mark.parametrize("name", GAMES)
def test_robots_stay_on_the_field_and_out_of_each_other(matches, name):
    played, F = matches[name], game(name).field.arrays
    pose, half = played["pose"][:, :, 160::7], played["half"]
    worst_wall, worst_pair = 1.0, 1.0
    for q in range(len(pose)):
        for k in range(pose.shape[2]):
            for i in range(MAX_ROBOTS):
                a = pose[q, i, k]
                worst_wall = min(worst_wall, structure_gap(F, *a, half[q, i]))
                for j in range(i):
                    gap = robot_gap(*a, half[q, i], *pose[q, j, k], half[q, j])
                    worst_pair = min(worst_pair, gap)
    assert worst_wall > -0.03
    assert worst_pair > -0.03


@pytest.mark.parametrize("name", GAMES)
def test_everybody_scores_collects_and_keeps_moving(matches, name):
    g = game(name)
    pose = matches[name]["pose"][:, :, 185:1230, :2].copy()
    F = g.field.arrays
    pose[:, :3, :, 0] = F.length - pose[:, :3, :, 0]
    if not g.mirrored:
        pose[:, :3, :, 1] = F.width - pose[:, :3, :, 1]
    moved = np.hypot(*np.moveaxis(np.diff(pose, axis=2), -1, 0)).sum(-1)
    assert np.median(moved) > 60
    assert (moved < 10).mean() < 0.1
    for kind in (0, 1):
        there = np.zeros(pose.shape[:3], bool)
        for _, x0, y0, x1, y1, *_ in g.places[g.places[:, 0] == kind]:
            inside = (pose > (x0 - 0.5, y0 - 0.5)) & (pose < (x1 + 0.5, y1 + 0.5))
            there |= inside.all(-1)
        assert there.any(-1).mean() > 0.9


def test_levels_differ_in_speed_and_robots_within_a_level_do_too(matches):
    played = play("2024", 60, 1, threads=4)
    speed = np.hypot(*np.moveaxis(np.diff(played["pose"][:, :, 185:1230, :2], axis=2), -1, 0)) / 0.1
    top = np.percentile(speed, 95, axis=-1)
    by_level = [top[played["level"] == k] for k in range(3)]
    medians = [np.median(v) for v in by_level]
    assert medians[0] < medians[1] < medians[2]
    assert all(np.percentile(v, 90) > 1.4 * np.percentile(v, 10) for v in by_level)


def test_written_tracks_read_and_measure_like_real_ones(matches, tmp_path):
    path = write("2023", matches["2023"], 4, tmp_path / "sim")
    tracks = load_tracks("2023sim", "sim", tmp_path)
    assert tracks.usable.all() and tracks.pos.shape == (12, 6, 1531, 2)
    assert set(json.loads(path.with_suffix(".levels.json").read_text())) == set(tracks.teams.flat)
    m = match_of(tracks, 0)
    rows = measure(m, label(m))
    assert all(0.5 < row["speed_p95"] < 6 for row in rows if np.isfinite(row["speed_p95"]))
    first = path.read_bytes()
    write("2023", matches["2023"], 4, tmp_path / "sim")
    assert load_tracks("2023sim", "sim", tmp_path).pos[0, 0, 400, 0] == tracks.pos[0, 0, 400, 0]
    assert len(first) == len(path.read_bytes())


# --- in the arena ---------------------------------------------------------------------

WITH_HUMANS = ArenaConfig(human_game="2025", human_share=1.0)


def test_arena_fills_up_with_human_like_robots():
    env = ArenaEnv(64, WITH_HUMANS, threads=4)
    env.reset(0)
    assert (env.state["lineup"] == HUMAN_MATCH).all()
    others = np.arange(MAX_ROBOTS) < env.state["n"][:, None]
    others[:, 0] = False
    assert (env.state["behaviour"][others] == HUMAN).all()
    assert (env.state["behaviour"][:, 0] == Behaviour.BRAIN).all()
    start = env.state["x"].copy()
    for _ in range(60):
        obs, reward, *_ = env.step(np.zeros((64, MAX_ROBOTS, 3), np.float32))
    assert np.isfinite(obs).all() and np.isfinite(reward).all()
    assert np.abs(env.state["x"] - start)[others].mean() > 0.5


def test_arena_has_none_by_default():
    env = ArenaEnv(512, threads=4)
    env.reset(0)
    assert not (env.state["behaviour"] == HUMAN).any()
    with pytest.raises(ValueError, match="unknown line-up"):
        env.reset(0, lineups=HUMAN_MATCH)


def test_human_settings_are_checked():
    with pytest.raises(ValueError, match="needs a human_game"):
        ArenaEnv(1, ArenaConfig(human_share=0.5))
    with pytest.raises(ValueError, match="is played on"):
        ArenaEnv(1, ArenaConfig(human_game="2023"))


def test_they_react_to_the_learner():
    """Two copies of the same worlds, in which only the learner drives differently."""
    paths = []
    for push in (0.0, 1.0):
        env = ArenaEnv(64, WITH_HUMANS, threads=4, autoreset=False, split="validation")
        env.reset(seeds=np.arange(2**31, 2**31 + 64, dtype=np.uint64), lineups=HUMAN_MATCH)
        a = np.zeros((64, MAX_ROBOTS, 3), np.float32)
        a[:, 0, 0] = push
        for _ in range(50):
            env.step(a)
        paths.append(np.stack((env.state["x"], env.state["y"]), -1)[:, 1:])
    assert (np.hypot(*np.moveaxis(paths[0] - paths[1], -1, 0)).max(1) > 0.3).mean() > 0.3
