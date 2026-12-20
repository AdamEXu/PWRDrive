import json

import numpy as np
import pytest

from pwrdrive.learned_driving.human_data import clean, register, segments, split, stats
from pwrdrive.learned_driving.human_data.fields import FEET, blocked, season

N = 1531


def test_split_is_disjoint_and_covers_every_season():
    saved = json.loads(split.SPLIT.read_text())
    held, dev = set(saved["held_out"]), set(saved["development"])
    assert not held & dev and not (held | dev) & set(saved["excluded"])
    assert set(saved["development_only"]) <= dev
    assert {e[:4] for e in held} == {e[:4] for e in dev} == {"2022", "2023", "2024"}
    assert 0.2 < len(held) / len(held | dev) < 0.3


def test_held_and_drawn_stretches_are_not_trusted():
    rng = np.random.default_rng(0)
    track = np.cumsum(rng.normal(0.2, 0.06, (80, 2)), axis=0)
    track[20:30] = track[20]
    track[50:65] = track[50] + np.linspace(0, 1, 15)[:, None] * (track[64] - track[50])
    track = track.round(2)
    ok = clean.trusted(track)
    assert ok[20] and not ok[21:30].any()
    assert not ok[52:63].any()
    assert ok[:20].all() and ok[31:49].all() and ok[66:].all()


def test_a_parked_robot_is_not_mistaken_for_a_dropout():
    rng = np.random.default_rng(1)
    track = (10 + rng.normal(0, 0.05, (3000, 2))).round(2)
    assert clean.trusted(track).mean() > 0.99


def test_two_robots_with_one_recording():
    rng = np.random.default_rng(0)
    feet = np.cumsum(rng.normal(0, 0.1, (6, 200, 2)), axis=1)
    feet[4] = feet[1]
    assert clean.copied(feet).tolist() == [False, True, False, False, True, False]


def test_jumps_split_a_track_and_islands_vanish():
    xy = np.c_[np.arange(60) * 0.2, np.zeros(60)]
    xy[20:23] += 5.0
    xy[40:] += 5.0
    ok, cut = clean.drop_jumps(xy, np.ones(60, bool))
    assert not ok[20:23].any() and ok[:20].all() and ok[23:].all()
    assert np.flatnonzero(cut).tolist() == [40]
    *_, state = clean.smooth(xy, ok, cut)
    assert (state[20:23] == clean.FILLED).all()


def test_long_gaps_stay_unknown_and_motion_is_recovered():
    t = np.arange(100) * clean.DT
    xy = np.c_[2 * np.sin(t), 1.5 * t]
    ok = np.ones(100, bool)
    ok[40:50] = False
    pos, vel, acc, state = clean.smooth(xy, ok, np.zeros(100, bool))
    assert (state[40:50] == clean.UNKNOWN).all() and np.isnan(pos[40:50]).all()
    assert np.abs(vel[5:35] - np.c_[2 * np.cos(t), np.full(100, 1.5)][5:35]).max() < 0.05
    assert np.abs(acc[5:35, 0] + 2 * np.sin(t[5:35])).max() < 0.1


@pytest.mark.parametrize("start", [0, 37, 900])
def test_the_start_of_the_match_is_found(start):
    rng = np.random.default_rng(start)
    moving = np.zeros(start + 1540)
    moving[:start] = rng.binomial(6, 0.02, start)
    phase = (np.arange(1540) * clean.DT) - 18
    share = np.interp(phase, clean.PROFILE_S, clean.PROFILE)
    moving[start:] = np.repeat(rng.binomial(6, share[::10]), 10)
    found, margin = clean.find_start(moving, np.full(len(moving), 6), 18.0)
    assert abs(found - start) <= 25 and margin > clean.MIN_MARGIN


def test_registration_undoes_a_mirrored_and_shifted_survey():
    rules = season(2022)
    rng = np.random.default_rng(0)
    points = rng.uniform((0, 0), rules.size, (60_000, 2))
    points = points[~blocked(rules, points, register.REACH)]
    recorded = points * [0.98, 1.0] + [0.25, -0.1]
    recorded[:, 0] = register.RECORDED[0] - recorded[:, 0]
    fitted = register.fit(recorded / FEET, np.array([[50.0, 10.0]] * 3), rules)
    assert fitted["flip"] == "turned, y mirrored"
    error = register.apply(recorded / FEET, fitted, rules) - points
    assert np.percentile(np.hypot(*error.T), 90) < 0.15


def match(tracks: dict[int, np.ndarray], year=2023) -> segments.Match:
    """Robots not given stand far apart in corners."""
    pos = np.zeros((6, N, 2))
    pos[:, :, 0] = np.array([8, 9.5, 11, 5.5, 7, 12.5])[:, None]
    pos[:, :, 1] = 0.5
    for r, track in tracks.items():
        pos[r] = track
    vel = np.gradient(pos, clean.DT, axis=1)
    return segments.Match(season(year), pos, vel, np.ones((6, N), bool), np.ones(6, bool))


def drive(*legs) -> np.ndarray:
    """(x, y, arrives at sample) legs, standing still between arrival and the next start."""
    samples, xs, ys = [0], [legs[0][0]], [legs[0][1]]
    for x, y, start, end in legs[1:]:
        samples += [start, end]
        xs += [xs[-1], x]
        ys += [ys[-1], y]
    grid = np.arange(N)
    return np.c_[np.interp(grid, samples, xs), np.interp(grid, samples, ys)]


def test_stop_trip_stop():
    m = match({0: drive((6, 7), (11, 7, 400, 425), (6, 7, 600, 625))})
    stops = m.stops[0]
    assert len(stops) == 3 and stops[1]["duration_s"] == pytest.approx(17.5, abs=0.5)
    found, _ = segments.trips(m)
    mine = [t for t in found if t["robot"] == 0]
    assert len(mine) == 2 and mine[0]["straight_m"] == pytest.approx(5, abs=0.3)
    assert mine[0]["free"] and mine[0]["peak_speed"] == pytest.approx(2.0, abs=0.05)


def test_unknown_samples_are_neither_stops_nor_trips():
    m = match({0: drive((6, 7), (11, 7, 400, 425))})
    for field in (m.pos, m.vel, m.speed):
        field[0, 300:420] = np.nan
    m.known[0, 300:420] = False
    assert all(s["end"] <= 300 or s["start"] >= 420 for s in m.stops[0])
    assert not [t for t in segments.trips(m)[0] if t["robot"] == 0]


def test_a_shadowing_defender_is_found_and_named():
    target = drive((4, 7), (9, 6, 500, 540), (6, 3, 545, 580), (3.5, 5, 585, 610))
    defender = drive((8, 5), (8, 5, 1, 2))
    lagged = np.roll(target, 4, axis=0) + [1.1, 0]
    defender[510:612] = lagged[510:612]
    defender[612:] = defender[611]
    m = match({4: target, 0: defender})
    clear, unclear = segments.defence(m, [])
    rows = clear + unclear
    assert len(rows) == 1 and {rows[0]["robot"], rows[0]["other"]} == {0, 4}
    assert rows[0]["robot"] == 0 and rows[0]["lead"] > 0


def test_passing_by_is_not_defence():
    m = match({4: drive((4, 7), (12, 7, 500, 540)), 0: drive((12, 6), (4, 6, 500, 540))})
    assert not segments.encounters(m)


def test_a_bend_around_a_parked_robot():
    x = np.clip(6 + 0.2 * (np.arange(N) - 500), 6, 11)
    mover = np.c_[x, 6.8 + np.exp(-((x - 8.5) ** 2))]
    m = match({0: mover, 1: np.tile([8.5, 6.8], (N, 1))})
    rows = segments.bends(m)
    assert [(r["robot"], r["other"]) for r in rows] == [(0, 1)]
    assert rows[0]["pass_m"] == pytest.approx(1.0, abs=0.1) and rows[0]["would_miss_m"] < 0.1
    straight = match({0: np.c_[x, np.full(N, 7.8)], 1: np.tile([8.5, 6.8], (N, 1))})
    assert not segments.bends(straight)


def test_measure_reports_speed_and_lost_ground():
    m = match({0: drive((6, 7), (11, 7, 400, 425), (6, 7, 600, 625))})
    rows = stats.measure(m, segments.label(m))
    assert rows[0]["trip_peak_speed"] == pytest.approx(2.0, abs=0.05)
    assert rows[0]["moving_share"] < 0.1 and rows[0]["defend_s"] == 0


def test_weighted_median():
    assert stats.weighted_median(np.array([1.0, 2.0, 10.0]), np.array([1.0, 2.0, 10.0])) == 10
