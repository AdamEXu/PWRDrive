"""`/dash/robots` as our cameras and tracker see the other robots.

`Feed` is the real `DashFeed` on robots placed by hand: every test here that goes through it
states something the exact ground truth cannot satisfy, except where it says so."""

from __future__ import annotations

import math
import struct
import subprocess
import sys
import time
from dataclasses import replace
from types import SimpleNamespace

import ntcore
import numpy as np
import pytest
from nt_rig import started
from nt_rig import until as wait_until
from test_dash_feed import bare_sim, every

import pwrdrive.app.cli as cli
from pwrdrive.belief import bumpers as b
from pwrdrive.belief.bumpers import Out
from pwrdrive.config.models import Config, RobotEntry, RobotSightConfig
from pwrdrive.dash_sim import contract as c
from pwrdrive.fakerobot.dash_feed import DashFeed
from pwrdrive.fakerobot.robot_sight import RobotSight, camera_layout, field_outline
from pwrdrive.fakerobot.robot_tracks import COLOURS, BumperDetection, SightTracker
from pwrdrive.perception.robot_detect import RobotDetection

SIGHT = RobotSightConfig()
QUIET = {"blackout_rate": 0.0, "lookalike_rate": 0.0, "worn_share": 0.0}
US = (8.27, 2.03, 0.0)
CLEAR = (US[0] + 2.0, US[1] + 2.0, 0.6)  # ahead and to the left, where front_left points
BLIND = {  # where we stand when CLEAR is
    "behind the red hub": (13.6, 4.03, math.pi),
    "in the blind wedge dead ahead": (*US[:2], math.radians(49)),
}
FAR = (14.0, 5.0, 0.6)  # behind the red hub from US


class Feed:
    def __init__(self, others: int = 1, truth: bool = False, seed: int = 0, **sight):
        names = ["blue"] + ["red", "blue"] * others
        self.config = Config(
            seed=seed,
            robots=tuple(RobotEntry(name=f"r{i}", alliance=names[i]) for i in range(1 + others)),
            robot_sight=RobotSightConfig(**{**QUIET, **sight}),
        )
        sim = SimpleNamespace(config=self.config, robot_alliance_names=names[: 1 + others])
        self.inst = ntcore.NetworkTableInstance.create()
        self.sub = every(self.inst, c.ROBOTS)
        self.now, self.t = 1_000_000_000, 0.0
        self.feed = DashFeed(self.inst, sim, now=lambda: self.now, boot=1, robots_truth=truth)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.sub.close()
        self.feed.close()
        ntcore.NetworkTableInstance.destroy(self.inst)

    def run(self, seconds: float, *poses) -> list[bytes]:
        """The /dash/robots values while the robots, ours first, stand or move as given."""
        for _ in range(round(seconds / c.LOOP_S)):
            at = [p(self.t) if callable(p) else p for p in poses]
            state = SimpleNamespace(
                robot_pose=np.array(at, float), robot_vel=np.zeros((len(at), 6)),
                robot_quat=np.tile([1.0, 0, 0, 0], (len(at), 1)), sim_time=self.t,
                match=SimpleNamespace(match_state=2, elapsed=30.0, clock=100.0, running=True),
            )  # fmt: skip
            self.feed.publish(state)
            self.now += 20_000
            self.t += c.LOOP_S
        return [bytes(v.value) for v in self.sub.readQueue()]

    def rows(self, seconds: float, *poses) -> list[list[tuple]]:
        return [c.unpack_robots(v) for v in self.run(seconds, *poses)]


ID, ALLIANCE, X, Y, VX, VY, HEADING, SIGMA, CONF, AGE = range(10)


# what the dashboard gets


@pytest.mark.parametrize("place", BLIND)
def test_a_robot_nobody_sees_ages_fades_and_is_dropped(place):
    with Feed(drop_sigma=100.0) as f:
        before = f.rows(2.0, US, CLEAR)[-1]
        assert len(before) == 1 and before[0][CONF] > 80
        after = f.rows(3.0, BLIND[place], CLEAR)
    listed = [r[0] for r in after if r]
    assert [len(r) for r in after] == [1] * len(listed) + [0] * (len(after) - len(listed))
    assert 1.2 <= len(listed) / 10 <= 2.1, "dropped within 2 s of the last look"
    assert {r[ID] for r in listed} == {before[0][ID]}
    ages, sigmas, confs = (np.array([r[k] for r in listed[2:]]) for k in (AGE, SIGMA, CONF))
    assert (np.diff(ages) >= 0).all() and ages[-1] >= 12
    assert (np.diff(sigmas) >= 0).all() and sigmas[-1] > 3 * before[0][SIGMA]
    assert (np.diff(confs) <= 0).all() and confs[-1] < 20
    where = np.array([r[X : Y + 1] for r in listed]) / 100
    assert np.hypot(*(where - CLEAR[:2]).T).max() < 1.0, "it is still where it was last seen"


def test_a_track_is_dropped_once_its_sigma_passes_the_limit():
    with Feed(drop_sigma=0.8) as f:
        f.run(2.0, US, CLEAR)
        after = f.rows(3.0, BLIND["behind the red hub"], CLEAR)
    listed = [r[0] for r in after if r]
    assert 0.5 <= len(listed) / 10 < 1.9, "sooner than the 2 s limit"
    assert max(r[SIGMA] for r in listed) * 0.05 <= 0.8 + 0.025


def test_a_track_whose_place_is_seen_empty_goes_sooner():
    kept = {}
    for name, us, them in (("hidden", BLIND["behind the red hub"], CLEAR), ("left", US, FAR)):
        with Feed(drop_sigma=100.0) as f:
            f.run(2.0, US, CLEAR)
            kept[name] = sum(len(r) for r in f.rows(3.0, us, them))
    assert 3 <= kept["left"] < kept["hidden"] - 5


def test_a_robot_in_clear_view_at_short_range_is_sharp_and_sure():
    errors = []
    for seed in range(8):
        with Feed(seed=seed) as f:
            values = f.rows(3.0, US, CLEAR)[10:]
        assert all(len(v) == 1 for v in values)
        for (r,) in values:
            errors.append(math.hypot(r[X] / 100 - CLEAR[0], r[Y] / 100 - CLEAR[1]))
            assert r[CONF] >= 80 and r[SIGMA] * 0.05 <= 0.2 and r[AGE] <= 3
            assert r[ALLIANCE] == c.Alliance.RED
    assert 0.01 < np.median(errors) < 0.15 and max(errors) < 0.4


def test_unknown_heading_alliance_and_velocity_use_the_contracts_values():
    packed = c.pack_robot(c.DetectedRobot(7, 0, 1.0, 2.0, None, None, None, 0.1, 0.4, 0.3))
    assert struct.unpack("<BBhhbbbBBB", packed) == (7, 0, 100, 200, -128, -128, -128, 2, 40, 3)
    with Feed(colour_votes=30, velocity_sigma=0.01) as f:
        first = next(v[0] for v in f.rows(1.0, US, CLEAR) if v)
        assert (first[ALLIANCE], first[VX], first[VY]) == (0, -128, -128)


@pytest.mark.parametrize(("turn", "known"), [(math.radians(225), True), (math.radians(45), False)])
def test_the_heading_is_known_only_once_a_telling_side_was_seen(turn, known):
    """The lowered intake covers the front bumper; the other three sides are alike."""
    with Feed(others=1) as f:
        kinds = f.feed.sight.kind
        kinds[0] = f.feed.sight.table.names.index("4765-2026-intake-down")
        rows = [r[0] for r in f.rows(2.0, US, (*CLEAR[:2], turn))[5:] if r]
    headings = [r[HEADING] for r in rows]
    if not known:
        assert set(headings) == {-128}
        return
    off = [math.remainder(h * 2 - math.degrees(turn), 360) for h in headings]
    assert -128 not in headings and np.abs(off).max() < 20


def test_fresh_ages_lie_in_the_latency_range():
    with Feed() as f:
        f.run(1.0, US, CLEAR)
        ages = []
        for _ in range(100):
            f.run(0.1, US, CLEAR)
            ages += [r.age for r in f.feed.sight.estimate()]
    lo, hi = SIGHT.latency_range
    assert len(ages) == 100
    assert lo - 1e-9 <= min(ages) and np.quantile(ages, 0.95) <= hi + 0.04
    assert 0.06 <= np.median(ages) <= 0.1 and len(np.round(ages, 3)) > 1


def weave(k: int):
    a, w = 1.3 * k, 0.5 + 0.15 * k
    return lambda t: (8.3 + 2.1 * math.cos(w * t + a), 4.0 + 2.9 * math.sin(0.8 * w * t + 2 * a),
                      0.7 * t + k)  # fmt: skip


def errors_of(seed: int, seconds: float = 25.0):
    """(error, sigma, age) of every track of moving robots, against the robot it follows."""
    out = []
    with Feed(others=3, seed=seed) as f:
        paths = [weave(k) for k in range(4)]
        for _ in range(round(seconds * 10)):
            f.run(0.1, *paths)
            sight = f.feed.sight
            truth = {m.id: paths[1 + m.robot](f.t - c.LOOP_S)
                     for m in sight.tracker.memory.values() if m.robot < 3}  # fmt: skip
            out += [(math.hypot(r.x - truth[r.id][0], r.y - truth[r.id][1]), r.sigma, r.age)
                    for r in sight.tracker.estimate(sight.t) if r.id in truth]  # fmt: skip
    return out


def test_the_published_sigma_is_calibrated():
    """A 2D Gaussian has 39% of its mass within 1 sigma and 86% within 2: to 10 points while seen.
    To 20 while coasting: the tracker expects a robot out of sight to slow down, and these never
    do. ``scripts.robot_sight_play stats`` measures both on robots driven through the physics."""
    error, sigma, age = np.array([row for seed in range(6) for row in errors_of(seed)]).T
    assert len(error) > 2000
    for rows, within in ((age < 0.15, 0.10), (age >= 0.15, 0.20)):
        assert np.mean(error[rows] <= sigma[rows]) == pytest.approx(0.39, abs=within)
        assert np.mean(error[rows] <= 2 * sigma[rows]) == pytest.approx(0.86, abs=within)


def test_the_seed_fixes_the_output():
    def go(seed, sight):
        with Feed(others=3, seed=seed) as f:
            f.feed.close()
            config = f.config.model_copy(update={"robot_sight": RobotSightConfig(**sight)})
            sim = SimpleNamespace(config=config, robot_alliance_names=["blue", "red"] * 2)
            f.feed = DashFeed(f.inst, sim, now=lambda: f.now, boot=1)
            return f.run(6.0, *(weave(k) for k in range(4)))

    noisy = {"blackout_rate": 0.5, "lookalike_rate": 0.5, "worn_share": 0.5}
    first = go(3, noisy)
    assert len(first) == 60 and first == go(3, noisy)
    assert first != go(4, noisy) and first != go(3, noisy | {"seed": 1})


def test_the_truth_switch_lists_every_robot_exactly():
    """This one is the old output; `test_dash_feed` holds it byte for byte to the 2D publisher."""
    with Feed(others=3, truth=True) as f:
        paths = [weave(k) for k in range(4)]
        values = f.run(1.0, *paths)
        assert f.feed.sight is None
    for k, value in enumerate(values):
        rows = c.unpack_robots(value)
        assert [r[ID] for r in rows] == [1, 2, 3]
        for r, path in zip(rows, paths[1:], strict=True):
            assert (r[X], r[Y]) == tuple(c.cm(v) for v in path(5 * k * c.LOOP_S)[:2])
            assert r[SIGMA:] == (0, 100, 0)


def test_one_robot_alone_publishes_empty_values():
    with Feed(others=0) as f:
        assert f.run(1.0, US) == [b""] * 10 and f.feed.sight is None


def test_a_field_element_makes_a_short_false_track():
    with Feed(lookalike_rate=2.0, lookalike_s=(0.6, 0.8)) as f:
        rows = [r for v in f.rows(20.0, (8.27, 4.0, 0.3), FAR) for r in v]
    bumps = [r for r in rows if min(abs(r[X] / 100 - 4.6256), abs(r[X] / 100 - 11.9154)) < 1.5]
    assert len({r[ID] for r in bumps}) >= 3


def test_a_reset_forgets_every_track():
    with Feed() as f:
        old = f.rows(2.0, US, CLEAR)[-1][0][ID]
        f.t = 0.0
        values = f.rows(1.0, US, CLEAR)
    assert values[0] == [] and values[-1][0][ID] == old + 1


@pytest.mark.build("box")
def test_empty_values_reach_a_subscriber_every_100_ms():
    """The dashboard hides a value 0.5 s after its timestamp. NT drops a repeat of the last value
    unless the publisher and the subscriber keep duplicates."""
    sim = bare_sim(["blue", "red"])
    state = sim.state()
    state.robot_pose[:] = [US, FAR]
    with started(sim, dash=True) as (server, client):
        sub = every(client.inst, c.ROBOTS)
        assert wait_until(lambda: client.inst.isConnected())
        start = time.monotonic()
        for k in range(100):
            server.publish(state)
            time.sleep(max(0.0, start + 0.02 * (k + 1) - time.monotonic()))
        time.sleep(0.3)
        got = [(v.serverTime, bytes(v.value)) for v in sub.readQueue()]
        sub.close()
    assert len(got) >= 18 and {v for _, v in got} == {b""}
    assert np.median(np.diff([t for t, _ in got])) == pytest.approx(100_000, rel=0.2)


# the tracker


def seen_at(*points, t=0.0, sigma=0.1, colour=0) -> list[BumperDetection]:
    fixed = {k: 0.0 for k in RobotDetection.__dataclass_fields__ if k in (
        "bearing_rad", "elevation", "sigma_along", "sigma_cross")}  # fmt: skip
    cov = np.eye(2) * sigma**2
    return [
        BumperDetection(body_xy=np.zeros(2), field_xy=np.array(p, float), cov=cov, slow=cov / 4,
                        alliance="unread", visible_fraction=1.0, confidence=0.9, range_m=2.0,
                        n_cols=99, estimator="", colour=colour, **fixed)
        for p in points
    ]  # fmt: skip


def nobody(xy):
    return np.zeros(len(xy))


def follow(tracker, t, frames, *points, **kw):
    for _ in range(frames):
        tracker.cycle(t, seen_at(*points, **kw), nobody)
        t += 0.04
    return t


def test_at_most_eight_tracks_are_listed_the_surest():
    tracker = SightTracker(SIGHT, 16.5, 8.0)
    spots = [(1.5 + 1.2 * k, 2.0 + 4.0 * (k % 2)) for k in range(12)]
    t = follow(tracker, 0.0, 6, *spots)
    t = follow(tracker, t, 6, *spots[:9])
    listed = tracker.estimate(t)
    assert len(listed) == c.MAX_ROBOTS == 8 and len(tracker.tracks) == 12
    assert len(c.pack_robots(listed)) == 8 * c.DASH_ROBOT.size
    assert [r.conf for r in listed] == sorted((r.conf for r in listed), reverse=True)
    assert all(min(math.dist((r.x, r.y), s) for s in spots[:9]) < 0.1 for r in listed)


def test_ids_are_unique_never_0_in_order_and_not_reused_within_10_s():
    tracker = SightTracker(SIGHT, 16.5, 8.0)
    tracker.ids.last = 253
    t, used, order = 0.0, {}, []
    rng = np.random.default_rng(0)
    for _ in range(40):
        spots = [(rng.uniform(1, 5), 2.0), (rng.uniform(8, 15), 6.0)]
        t = follow(tracker, t, 6, *spots, sigma=0.05)
        ids = [r.id for r in tracker.estimate(t)]
        assert 0 not in ids and len(ids) == len(set(ids)) <= 8
        order += [k for k in sorted(ids, key=lambda k: (k - 254) % 255) if k not in used]
        for k in ids:
            assert k not in used or t - used[k] < 2.5, "an id came back"
            used[k] = t
        t += 0.3
    assert len(order) > 20 and order == [(253 + k) % 255 + 1 for k in range(len(order))]


@pytest.mark.parametrize(("colours", "left"), [((0, 1), 1), ((1, 0), 1), ((1, 2), 2)])
def test_two_tracks_that_close_in_are_one_robot_unless_both_colours_are_read(colours, left):
    tracker = SightTracker(SIGHT, 16.5, 8.0)
    for k in range(80):
        t, gap = 0.04 * k, max(0.9 - 0.01 * k, 0.3)
        tracker.cycle(t, view(5.0, colours[0]) + view(5.0 + gap, colours[1]), nobody)
        if k == 10:
            older = tracker.estimate(t)[0].id
            assert len(tracker.tracks) == 2
    ids = [r.id for r in tracker.estimate(t)]
    assert len(tracker.tracks) == len(ids) == left and older in ids
    assert set(tracker.memory) == {tr.track_id for tr in tracker.tracks}


def view(x, colour=0, camera=0, y=4.0, sigma=0.1):
    return [replace(d, alliance=COLOURS[colour], camera=camera)
            for d in seen_at((x, y), colour=colour, sigma=sigma)]  # fmt: skip


def test_of_two_colours_in_one_place_the_one_still_read_stays():
    tracker = SightTracker(SIGHT, 16.5, 8.0)
    for k in range(60):
        tracker.cycle(0.04 * k, view(5.0, 1) + view(5.0 + max(0.9 - 0.02 * k, 0.1), 2), nobody)
    assert len(tracker.estimate(0.04 * k)) == 2
    for k in range(60, 66):
        tracker.cycle(0.04 * k, view(5.0, 1), nobody)
    listed = tracker.estimate(0.04 * k)
    assert [r.alliance for r in listed] == [c.Alliance.RED]


@pytest.mark.parametrize(("camera", "robots"), [(1, 1), (0, 2)])
def test_another_cameras_view_beside_a_robot_is_the_same_robot(camera, robots):
    tracker = SightTracker(SIGHT, 16.5, 8.0)
    for k in range(20):
        both = view(5.0, 1) + (view(5.0, 0, camera, 4.75, 0.3) if k > 9 else [])
        tracker.cycle(0.04 * k, both, nobody)
    assert len(tracker.tracks) == robots


@pytest.mark.parametrize(
    ("colours", "camera", "left"),
    [((1, 1), 1, 1), ((1, 1), 0, 2), ((1, 2), 1, 2), ((1, 0), 1, 2)],
    ids=["same robot", "seen at once", "two colours", "colour not read"],
)
def test_tracks_a_little_apart_are_one_robot_if_of_one_colour_and_never_seen_at_once(
    colours, camera, left
):
    tracker = SightTracker(SIGHT, 16.5, 8.0)
    listed = []
    for k in range(120):
        gap = max(1.6 - 0.02 * k, 0.62)
        tracker.cycle(0.04 * k, view(5.0, colours[0]) + view(5.0 + gap, colours[1], camera), nobody)
        if k == 12:
            older = {r.id for r in tracker.estimate(0.04 * k)}
            assert len(older) == 2
        if k >= 80:
            listed.append({r.id for r in tracker.estimate(0.04 * k)})
    assert all(min(older) in ids for ids in listed)
    assert np.mean([len(ids) == left for ids in listed]) >= 0.75


def test_two_robots_seen_at_once_stay_two_when_the_camera_loses_one():
    tracker = SightTracker(SIGHT, 16.5, 8.0)
    for k in range(80):
        gap = max(1.6 - 0.02 * k, 0.62)
        tracker.cycle(0.04 * k, view(5.0, 1) + view(5.0 + gap, 1, int(k > 20)), nobody)
    assert len(tracker.estimate(0.04 * k)) == 2


def test_two_robots_one_camera_sees_stay_two_when_another_sees_one_of_them_better():
    tracker = SightTracker(SIGHT, 16.5, 8.0)
    for k in range(60):
        gap = max(1.6 - 0.02 * k, 0.7)
        better = [replace(d, confidence=0.95) for d in view(5.0, 1, 1)]
        tracker.cycle(0.04 * k, better + view(5.0, 1) + view(5.0 + gap, 1), nobody)
    assert len(tracker.estimate(0.04 * k)) == 2


def test_two_robots_seen_at_once_stay_two_when_older_tracks_take_theirs_over():
    tracker = SightTracker(SIGHT, 16.5, 8.0)
    most = 0
    for k in range(200):
        right = 8.0 - min(0.02 * max(k - 80, 0), 2.3)
        seen = view(5.0, 1, 1) + view(right, 1, 2)
        if 10 <= k < 70:
            off = max(1.6 - 0.02 * k, 0.6)
            seen += view(5.0 - off, 1) + view(right + off, 1)
        tracker.cycle(0.04 * k, seen, nobody)
        most = max(most, len(tracker.tracks))
        if k == 80:
            assert most == 4 and [tr.track_id for tr in tracker.tracks] == [0, 1]
    assert len(tracker.estimate(0.04 * k)) == 2


def test_a_track_remembers_only_living_tracks_seen_beside_it():
    tracker = SightTracker(SIGHT, 16.5, 8.0)
    for k in range(400):
        passing = view(8.0 + k // 80, 1) if k % 80 < 10 else []
        tracker.cycle(0.04 * k, view(5.0, 1) + passing, nobody)
        tracker.estimate(0.04 * k)
        for j, m in tracker.memory.items():
            assert m.beside <= tracker.memory.keys() - {j}
    assert len(tracker.tracks) == 1


def test_a_track_that_takes_another_over_was_read_when_that_one_was():
    tracker = SightTracker(SIGHT, 16.5, 8.0)
    for k in range(120):
        t = 0.04 * k
        seen = view(5.0, int(k < 10)) + view(5.0, 2 if k < 20 else 0, y=6.0)
        if k >= 20 and (k < 30 or len(tracker.tracks) == 3):
            seen += view(5.0 + max(1.6 - 0.02 * (k - 20), 0.6), 1, 1)
        tracker.cycle(t, seen, nobody)
        if k == 29:
            assert len(tracker.tracks) == 3
    assert len(tracker.tracks) == 2
    for k in range(120, 240):
        near = view(5.0, y=max(6.0 - 0.02 * (k - 120), 4.2))
        tracker.cycle(0.04 * k, view(5.0) + near, nobody)
    assert [r.alliance for r in tracker.estimate(0.04 * k)] == [c.Alliance.RED]


@pytest.mark.parametrize("misread", [1, 3])
def test_a_robot_beside_another_is_not_taken_for_it_when_its_first_reads_are_wrong(misread):
    tracker = SightTracker(SIGHT, 16.5, 8.0)
    for k in range(60):
        seen = view(5.0, 1, 0, 4.0, 0.08)
        if k >= 40:
            seen += view(5.7, 1 if k < 40 + misread else 2, 1, 4.0, 0.08)
        tracker.cycle(0.04 * k, seen, nobody)
        assert len(tracker.tracks) == (1 if k < 40 else 2)
    listed = tracker.estimate(0.04 * k)
    assert sorted(r.alliance for r in listed) == [c.Alliance.RED, c.Alliance.BLUE]


def beside_a_red_one(gap, speed, red_until, seed):
    """A blue robot shows up at 2 s, ``gap`` from a red one, and drives off at ``speed``; another
    camera saw the red one. Yields the blue one's place and the listing over the next 3 s."""
    tracker, rng = SightTracker(SIGHT, 16.5, 8.0), np.random.default_rng(seed)
    for k in range(125):
        t = 0.04 * k
        blue = 5.0 + gap + speed * max(t - 2.0, 0.0)
        dx, dy = rng.normal(0.0, 0.08, (2, 2))
        seen = view(5.0 + dx[0], 1, 0, 4.0 + dy[0], 0.08) if t < red_until else []
        if t >= 2.0:
            seen += view(blue + dx[1], 2, 1, 4.0 + dy[1], 0.08)
        tracker.cycle(t, seen, nobody)
        if t >= 2.0:
            yield (blue, 4.0), tracker.estimate(t)


def share(rows, alliance):
    return np.mean([any(r.alliance == alliance and math.dist((r.x, r.y), blue) < 0.4
                        for r in listed) for blue, listed in rows])  # fmt: skip


def test_a_robot_that_shows_up_beside_a_lost_one_does_not_take_its_colour():
    rows = [row for seed in range(8) for row in beside_a_red_one(0.62, 1.5, 1.5, seed)]
    assert share(rows, c.Alliance.BLUE) > 0.85 and share(rows, c.Alliance.RED) < 0.05


def test_a_robot_that_shows_up_beside_one_still_seen_is_listed():
    rows = [row for seed in range(8) for row in beside_a_red_one(0.55, 0.0, 99.0, seed)]
    assert share(rows, c.Alliance.BLUE) > 0.8 and share(rows, c.Alliance.RED) == 0.0


def test_no_robot_is_inside_ours():
    tracker = SightTracker(SIGHT, 16.5, 8.0)
    t = follow(tracker, 0.0, 20, (5.0, 4.0)) - 0.04
    (seen,) = tracker.estimate(t, np.array([5.3, 4.0]))
    assert math.dist((seen.x, seen.y), (5.3, 4.0)) == pytest.approx(0.85) and seen.x < 5.3
    for us in ((5.6, 4.0), (5.3, 4.0), (5.0, 4.0)):
        (unseen,) = tracker.estimate(t + 0.5, np.array(us))
        assert math.dist((unseen.x, unseen.y), us) == pytest.approx(0.85)


@pytest.mark.parametrize("speed", [1.5, 3.0, 4.5])
def test_a_robot_that_rams_us_unseen_stays_listed_where_it_hit(speed):
    tracker, us = SightTracker(SIGHT, 16.5, 8.0), np.array([8.0, 4.0])
    for k in range(26):
        t = 0.04 * k
        tracker.cycle(t, view(6.6 - speed * (1.0 - t), 1), nobody)
    for k in range(1, 100):
        listed = tracker.estimate(t + 0.02 * k, us)
        assert all(math.dist((r.x, r.y), us) > 0.84 for r in listed)
        if 0.5 < 0.02 * k < 1.2:
            assert len(listed) == 1 and math.dist((listed[0].x, listed[0].y), (7.1, 4.0)) < 0.3
    assert not tracker.estimate(t + 2.05, us) and not tracker.tracks


def test_a_track_left_beside_us_goes_once_its_place_is_seen_empty():
    tracker, us = SightTracker(SIGHT, 16.5, 8.0), np.array([8.0, 4.0])
    t = follow(tracker, 0.0, 25, (7.1, 4.0))
    assert tracker.estimate(t, us)
    for _ in range(40):
        tracker.cycle(t, [], lambda xy: np.full(len(xy), 0.95))
        listed = tracker.estimate(t, us)
        t += 0.04
    assert not listed and not tracker.tracks


def test_two_drop_limits():
    tracker = SightTracker(SIGHT.model_copy(update={"accel_psd": 0.01}), 16.5, 8.0)
    t = follow(tracker, 0.0, 50, (5.0, 4.0), sigma=0.02) - 0.04
    assert tracker.estimate(t + SIGHT.drop_age - 0.01)
    assert not tracker.estimate(t + SIGHT.drop_age + 0.01)
    tracker = SightTracker(SIGHT, 16.5, 8.0)
    t = follow(tracker, 0.0, 50, (5.0, 4.0)) - 0.04
    last = [r for k in range(40) for r in tracker.estimate(t + 0.05 * k)][-1]
    assert last.age < SIGHT.drop_age and 1.2 < last.sigma <= SIGHT.drop_sigma


def test_the_alliance_needs_several_reads():
    tracker = SightTracker(SIGHT, 16.5, 8.0)
    t = follow(tracker, 0.0, SIGHT.colour_votes - 1, (5.0, 4.0), colour=2)
    assert tracker.estimate(t)[0].alliance == c.Alliance.UNKNOWN
    t = follow(tracker, t, 1, (5.0, 4.0), colour=2)
    assert tracker.estimate(t)[0].alliance == c.Alliance.BLUE


# the bumper recognition


CAMS = camera_layout()
PARAMS = b.params(SIGHT)
RING = np.zeros((4, b.CELLS))


def table(*covers, size=(0.9144, 0.9144)) -> b.Table:
    covers = np.array(covers)
    period = np.array([b._period(np.array(size), k) for k in covers])
    return b.Table(tuple("abc")[: len(covers)], np.array([size] * len(covers)), covers, period)


def look(pose, n=4000, cover=RING, outline=None, seed=0, others=(), vel=(0.0, 0.0)):
    """n frames of front_left on a robot at ``pose`` in our frame: (rows seen, chance)."""
    robots = np.array([pose, *others], float)
    m = len(robots)
    noise = b.draw_noise(np.random.default_rng(seed), (n, 1, m))
    out = b.see(PARAMS, table(cover), CAMS[:1], np.zeros((n, 3)), np.zeros((n, 3)),
                np.broadcast_to(robots, (n, m, 3)), np.broadcast_to(np.array(vel), (n, m, 2)),
                np.zeros((n, m), int), np.ones((n, m), int),
                np.zeros((0, 5)) if outline is None else outline, noise)[:, 0, 0]  # fmt: skip
    return out[out[:, Out.SEEN] > 0], out[0, Out.P]


def ahead(d: float, turn: float = 0.0) -> tuple[float, float, float]:
    """``d`` metres along front_left's axis, one side square to it unless turned."""
    x, y, axis = CAMS[0, 0], CAMS[0, 1], CAMS[0, 3]
    return x + d * math.cos(axis), y + d * math.sin(axis), axis + turn


def split(rows, pose):
    """Errors along and across the line to the robot."""
    e = rows[:, [Out.X, Out.Y]] - pose[:2]
    u = np.array([math.cos(CAMS[0, 3]), math.sin(CAMS[0, 3])])
    return e @ u, e @ (-u[1], u[0])


def rms(x) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def test_the_error_grows_with_range_and_with_speed():
    sizes = []
    for d in (2.0, 4.0, 6.0, 8.0):
        rows, _ = look(ahead(d))
        along, across = split(rows, ahead(d))
        sizes.append(rms(np.hypot(along, across)))
        assert rms(along) == pytest.approx(rms(rows[:, Out.ALONG]), rel=0.15)
    assert (np.diff(sizes) > 0.03).all() and sizes[-1] > 4 * sizes[0]
    still, fast = (split(look(ahead(2.0), vel=v)[0], ahead(2.0)) for v in ((0, 0), (4.0, 4.0)))
    assert rms(fast[0]) > rms(still[0]) * 1.1


def test_a_full_side_at_2_m_is_strong_and_a_sliver_past_a_wall_is_weak_or_nothing():
    pose = ahead(2.0)
    _, strong = look(pose)
    assert strong > 0.95
    axis = CAMS[0, 3]

    def wall(shown: float):
        """Stands 1 m from the lens and leaves ``shown`` metres of the bumper's end in view."""
        end = (0.4572 - shown) * 1.0 / (2.0 - 0.4572)
        at = np.array([[1.0, -3.0], [1.0, end]])
        turn = np.array([[math.cos(axis), math.sin(axis)], [-math.sin(axis), math.cos(axis)]])
        return np.array([[*(at @ turn + CAMS[0, :2]).ravel(), 9.0]])

    chances = [look(pose, outline=wall(s))[1] for s in (0.9, 0.45, 0.15, 0.0)]
    assert chances == sorted(chances, reverse=True) and chances[-1] == 0.0
    rows, _ = look(pose, outline=wall(0.15))
    assert rows[:, Out.CROSS].mean() > 4 * look(pose)[0][:, Out.CROSS].mean()

    far = ahead(7.0)
    sliver = np.array([[*wall(0.0)[0, :4], 9.0]])
    assert look(far, outline=sliver)[1] < look(far)[1] / 2


def test_a_half_hidden_robot_is_misplaced_along_its_hidden_side():
    pose = ahead(3.0)
    x, y, axis = CAMS[0, 0], CAMS[0, 1], CAMS[0, 3]
    near = np.array([x + math.cos(axis), y + math.sin(axis)])
    left = np.array([-math.sin(axis), math.cos(axis)])
    screen = np.array([[*near, *(near - 3 * left), 9.0]])
    whole, half = look(pose)[0], look(pose, outline=screen)[0]
    assert half[:, Out.VISIBLE].mean() == pytest.approx(0.5, abs=0.07)
    along, across = split(half, pose)
    clean = split(whole, pose)
    assert rms(across) > 3 * rms(clean[1]) and rms(across) > 1.5 * rms(along)
    assert across.mean() > 0.15, "towards the half that shows"
    assert rms(across) < 1.6 * rms(half[:, Out.CROSS])
    assert half[:, Out.CROSS].mean() > 1.3 * half[:, Out.ALONG].mean()


@pytest.mark.parametrize("side", (-1, 1))
@pytest.mark.parametrize("turn", (0.0, 0.4, 0.8))
def test_a_robot_cut_off_by_the_views_edge_is_placed_by_the_end_that_shows(side, turn, monkeypatch):
    off = CAMS[0, 3] + side * CAMS[0, 4] / 2
    pose = (CAMS[0, 0] + 2 * math.cos(off), CAMS[0, 1] + 2 * math.sin(off), off + turn)
    errors, stated = [], []
    for params in (PARAMS, PARAMS._replace(cut_gain=0.0)):
        monkeypatch.setitem(globals(), "PARAMS", params)
        rows, _ = look(pose)
        assert 0.2 < rows[:, Out.VISIBLE].mean() < 0.8
        errors.append(rms(np.hypot(*(rows[:, [Out.X, Out.Y]] - pose[:2]).T)))
        stated.append(rms(np.hypot(rows[:, Out.ALONG], rows[:, Out.CROSS])))
    assert errors[0] < 0.15 and errors[0] < 0.6 * errors[1]
    assert errors[0] < stated[0] < 0.6 * stated[1]


@pytest.mark.parametrize("side", (-1, 1))
def test_a_cut_off_robot_whose_other_end_is_hidden_is_not_placed_by_it(side):
    cam, half = CAMS[0], CAMS[0, 4] / 2
    off = cam[3] + side * half
    pose = (cam[0] + 2 * math.cos(off), cam[1] + 2 * math.sin(off), off)
    edge, inner = (cam[3] + side * a for a in (0.8 * half, 0.0))
    wall = np.array([[cam[0] + math.cos(edge), cam[1] + math.sin(edge),
                      cam[0] + math.cos(inner), cam[1] + math.sin(inner), 9.0]])  # fmt: skip
    hidden, free = look(pose, outline=wall)[0], look(pose)[0]
    assert 0 < hidden[:, Out.VISIBLE].mean() < free[:, Out.VISIBLE].mean()
    error = rms(np.hypot(*(hidden[:, [Out.X, Out.Y]] - pose[:2]).T))
    assert hidden[:, Out.CROSS].mean() > 2 * free[:, Out.CROSS].mean()
    assert error < 1.6 * rms(np.hypot(hidden[:, Out.ALONG], hidden[:, Out.CROSS]))


def test_gaps_and_blocked_bumpers_are_detected_worse():
    pose = ahead(7.0, math.pi)  # its front faces us
    gap, blocked = RING.copy(), RING.copy()
    gap[0, 3:13] = 1.0
    blocked[0] = 0.39  # our own robot's with its intake down
    (whole, p0), (parted, p1), (covered, p2) = (look(pose, cover=k) for k in (RING, gap, blocked))
    assert p1 < p0 - 0.15 and p2 < p0 - 0.1
    for worse in (parted, covered):
        assert len(worse) < 0.9 * len(whole)
        assert worse[:, Out.ALONG].mean() >= whole[:, Out.ALONG].mean()
    nothing = RING.copy()
    nothing[0] = 1.0
    assert look(pose, cover=nothing)[1] == 0.0


def test_a_robot_in_between_hides_the_one_behind():
    assert look(ahead(5.0), others=[ahead(2.5)])[1] == 0.0
    assert look(ahead(2.5), others=[ahead(5.0)])[1] > 0.9


def test_a_bump_hides_only_what_stands_close_behind_it():
    def crest(d):
        axis = CAMS[0, 3]
        at = np.array(ahead(d)[:2])
        side = 2 * np.array([-math.sin(axis), math.cos(axis)])
        return np.array([[*(at - side), *(at + side), 0.16542]])

    assert look(ahead(5.0), outline=crest(2.0))[1] > 0.9
    assert look(ahead(5.0), outline=crest(4.4))[1] == 0.0


def test_headings_by_what_shows():
    corner, one_side = look(ahead(3.0, 0.6))[0], look(ahead(3.0))[0]
    for rows, turn in ((corner, 0.6), (one_side, 0.0)):
        assert rows[:, Out.PERIOD] == pytest.approx(math.pi / 2)
        off = rows[:, Out.HEADING] - (CAMS[0, 3] + turn)
        off = (off + math.pi / 4) % (math.pi / 2) - math.pi / 4
        assert rms(off) == pytest.approx(rms(rows[:, Out.HEADING_SIGMA]), rel=0.1)
    far = [look(ahead(6.0, turn))[0][:, Out.HEADING_SIGMA].mean() for turn in (0.6, 0.0)]
    assert far[0] < far[1]
    short = RING.copy()
    short[:, 3:] = 1.0
    assert np.isnan(look(ahead(2.0), cover=short)[0][:, Out.HEADING]).all()
    front = RING.copy()
    front[0, 4:12] = 1.0
    assert look(ahead(2.0, math.pi), cover=front)[0][0, Out.PERIOD] == pytest.approx(2 * math.pi)
    assert look(ahead(2.0), cover=front)[0][0, Out.PERIOD] == pytest.approx(math.pi / 2)


def test_wear_weakens_the_detection_and_the_colour():
    pose = ahead(6.5)
    n = 1000
    noise = b.draw_noise(np.random.default_rng(0), (n, 1, 1))
    new, worn = (
        b.see(PARAMS, table(RING), CAMS[:1], np.zeros((n, 3)), np.zeros((n, 3)),
              np.broadcast_to(np.array(pose), (n, 1, 3)), np.zeros((n, 1, 2)),
              np.zeros((n, 1), int), np.ones((n, 1), int), np.zeros((0, 5)), noise,
              wear=np.full((n, 1), w))[:, 0, 0]
        for w in (0.0, 1.0)
    )  # fmt: skip
    assert worn[0, Out.P] < new[0, Out.P]
    seen = [k[k[:, Out.SEEN] > 0, Out.ALLIANCE] for k in (new, worn)]
    assert np.mean(seen[1] == 0) > np.mean(seen[0] == 0) + 0.1


def test_a_batch_is_its_worlds_one_by_one():
    rng = np.random.default_rng(5)
    w, n = 32, 5
    args = [
        np.column_stack([rng.uniform(2, 14, w), rng.uniform(1, 7, w), rng.uniform(-3, 3, w)]),
        rng.normal(size=(w, 3)),
        np.stack([rng.uniform(1, 15, (w, n)), rng.uniform(1, 7, (w, n)),
                  rng.uniform(-3, 3, (w, n))], -1),
        rng.normal(size=(w, n, 2)), rng.integers(-1, 2, (w, n)), rng.integers(1, 3, (w, n)),
    ]  # fmt: skip
    noise = b.draw_noise(rng, (w, len(CAMS), n))
    real, outline = b.load_table(SIGHT.bumpers), b.box_outline(8.0, 4.0, 0.6, 0.6, 1.5)
    batch = b.see(PARAMS, real, CAMS, *args, outline, noise)
    assert batch.shape == (w, len(CAMS), n, b.FIELDS) and (batch[..., Out.SEEN] > 0).sum() > 30
    for k in range(w):
        one = b.see(PARAMS, real, CAMS, *(a[k : k + 1] for a in args), outline, noise[k : k + 1])
        np.testing.assert_array_equal(one[0], batch[k])


def test_the_bumper_table(tmp_path):
    real = b.load_table(SIGHT.bumpers)
    down = real.names.index("4765-2026-intake-down")
    assert real.cover[down, 0].max() == pytest.approx(0.39) and not real.cover[down, 1:].any()
    up = real.names.index("4765-2026-intake-up")
    assert np.degrees(real.period[[up, down]]).tolist() == [90, 360]
    assert len(real.names) > 10 and (real.size > 0.6).all() and (real.size < 1.05).all()
    gap = real.cover[real.names.index("2026-967")]
    assert (gap[0] == 1).sum() == 6 and not gap[1:].any(), "356 of 806 mm open in its front only"
    rear = real.cover[real.names.index("2026-359"), 2]
    assert rear[:8].sum() > 3 and not rear[9:].any(), "a gap towards the left end of its rear"
    for name, side in (("2023-695", 0), ("2023-2930", 0), ("2022-971", 0), ("2022-971", 2),
                       ("2023-3737", 1), ("2023-3737", 3), ("2026-7769", 2)):  # fmt: skip
        assert (real.cover[real.names.index(name), side] == 1).any()
    path = tmp_path / "t.csv"
    head = "robot,length_m,width_m,side,from_m,to_m,cover,what,source\n"
    path.write_text(head + "a,0.8,1.0,front,0.0,0.5,1,gap,x\na,0.8,1.0,rear,0.0,0.5,1,gap,x\n")
    one = b.load_table(path)
    assert one.cover[0, 0].tolist() == one.cover[0, 2].tolist() == [0.0] * 8 + [1.0] * 8
    assert one.period[0] == pytest.approx(math.pi)
    path.write_text(head + "a,0.8,1.0,front,0.5,0.0,1,gap,x\n")
    with pytest.raises(ValueError, match="bad span"):
        b.load_table(path)


def test_the_held_out_robots_are_a_fifth_of_every_season():
    train, held = (b.load_table(SIGHT.bumpers, split).names for split in ("train", "held_out"))
    assert sorted(train + held) == sorted(b.load_table(SIGHT.bumpers).names)
    assert {n for n in train + held if n.startswith("4765")} <= set(train)
    count = {}
    for names in (train, held):
        for n in names:
            if not n.startswith("4765"):
                count.setdefault(n[:4], [0, 0])[names is held] += 1
    assert count == {"2022": [3, 1], "2023": [6, 1], "2024": [8, 2], "2025": [10, 3],
                     "2026": [18, 4]}  # fmt: skip
    with pytest.raises(ValueError, match="no robots in split"):
        b.load_table(SIGHT.bumpers, "none")


def test_the_bumper_module_needs_no_simulator():
    code = "import sys, pwrdrive.belief.bumpers; print([m for m in ('mujoco', 'ntcore', " \
           "'pwrdrive.core', 'pwrdrive.fakerobot') if m in sys.modules])"  # fmt: skip
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


def test_the_outline_is_the_simulators_field():
    import tomllib

    with Config().field_file.open("rb") as fh:
        rows = field_outline(tomllib.load(fh))
    assert len(rows) == 4 * (2 + 2 + 2 + 2 * 4) + 4
    hub = rows[:4, :4].reshape(-1, 2)
    assert hub.min(0) == pytest.approx((4.0287, 3.4376)) and hub.max(0)[1] == pytest.approx(4.6314)


def test_the_cost_is_far_below_a_tick():
    sim = SimpleNamespace(config=Config(robots=tuple(RobotEntry(name=str(i)) for i in range(6))))
    sight = RobotSight(sim, 0, [1, 2, 3, 4, 5], [1, 2, 1, 2, 1, 2])
    paths = [weave(k) for k in range(6)]
    spent = []
    for k in range(400):
        poses = np.array([p(k * c.LOOP_S) for p in paths])
        a = time.perf_counter()
        sight.step(SimpleNamespace(robot_pose=poses, sim_time=k * c.LOOP_S))
        if k % c.ROBOTS_LOOPS == 0:
            sight.estimate()
        spent.append(time.perf_counter() - a)
    assert np.median([s for s in spent if s > 2e-5]) < 0.003


def test_the_truth_switch_needs_the_dash_switch(capsys):
    with pytest.raises(SystemExit):
        cli.main(["run", "--robots-truth"])
    assert "--robots-truth needs --dash" in capsys.readouterr().err
