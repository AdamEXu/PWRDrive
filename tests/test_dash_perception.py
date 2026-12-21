import math

import pytest

from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.perception import REUSE_S, IdIssuer, Tracker
from pwrdrive.dash_sim.world import Robot
from pwrdrive.learned_driving.field import load_field
from pwrdrive.learned_driving.human_config import game


@pytest.fixture(scope="module")
def field():
    return load_field(game("2026").field_path).arrays


def test_ids_are_issued_in_turn_never_0_and_wrap_255_to_1():
    ids = IdIssuer()
    got = [ids.issue(0.0, set()) for _ in range(256)]
    assert got[:3] == [1, 2, 3] and got[254] == 255 and got[255] == 1
    assert 0 not in got


def test_an_id_is_not_reused_within_10_s_of_its_drop():
    ids = IdIssuer()
    ids.last = 254
    assert ids.issue(0.0, set()) == 255
    ids.drop(255, 1.0)
    ids.drop(1, 1.0)
    assert ids.issue(5.0, set()) == 2
    ids.last = 254
    assert ids.issue(1.0 + REUSE_S - 0.01, set()) == 2
    ids.last = 254
    assert ids.issue(1.0 + REUSE_S, set()) == 255


def test_ids_in_use_are_skipped_and_none_qualifies_when_all_are_taken():
    ids = IdIssuer()
    assert ids.issue(0.0, {1, 2}) == 3
    assert ids.issue(0.0, set(range(1, 256))) is None
    for k in range(1, 256):
        ids.drop(k, 0.0)
    assert ids.issue(9.0, set()) is None
    assert ids.issue(10.0, set()) == 4


def robots(t: float) -> list[Robot]:
    out = []
    for k in range(5):
        a = 0.3 * t + k * 1.2
        out.append(Robot(8.27 + (2 + k) * math.cos(a), 4.03 + 2.5 * math.sin(a), a,
                         -0.3 * (2 + k) * math.sin(a), 0.75 * math.cos(a), 0.0, 0.45, k < 2))
    return out  # fmt: skip


def run(field, perfect: bool, seconds: float, seed: int = 1):
    tr = Tracker(field, seed=seed, perfect=perfect)
    values = []
    for k in range(round(seconds / c.LOOP_S)):
        t = k * c.LOOP_S
        truth = robots(t)
        tr.step(t, (2.0, 2.0), truth)
        if k % 5 == 0:
            listed, by_robot = tr.estimate(t)
            values.append((t, truth, listed, by_robot))
    return values


def test_perfect_perception_is_the_truth(field):
    for _, truth, listed, by_robot in run(field, True, 5.0):
        assert len(listed) == 5
        assert sorted(by_robot) == [1, 2, 3, 4, 5]
        for j, track in by_robot.items():
            r = next(x for x in listed if x.id == track)
            real = truth[j - 1]
            assert (r.x, r.y, r.vx, r.vy, r.heading) == (real.x, real.y, real.vx, real.vy, real.yaw)
            assert (r.sigma, r.conf, r.age) == (0.0, 1.0, 0.0)
            assert r.alliance == (c.Alliance.BLUE if real.blue else c.Alliance.RED)
    ids = {r.id for _, _, listed, _ in run(field, True, 5.0) for r in listed}
    assert ids == {1, 2, 3, 4, 5}


def test_realistic_perception(field):
    values = run(field, False, 120.0)
    ids, ages, sigmas, unknown_heading, unknown_v, false_tracks = set(), [], [], 0, 0, 0
    for _, truth, listed, by_robot in values:
        assert len(listed) <= c.MAX_ROBOTS
        assert len({r.id for r in listed}) == len(listed) and all(r.id for r in listed)
        c.pack_robots(listed)
        false_tracks += len(listed) - len(by_robot)
        for r in listed:
            ids.add(r.id)
            ages.append(r.age)
            sigmas.append(r.sigma)
            unknown_heading += r.heading is None
            unknown_v += r.vx is None
            assert 0.0 <= r.conf <= 1.0
        for j, track in by_robot.items():
            r = next(x for x in listed if x.id == track)
            assert math.dist((r.x, r.y), (truth[j - 1].x, truth[j - 1].y)) < 3.0
    assert len(ids) > 5, "robots hidden for long are dropped and come back as new tracks"
    assert false_tracks > 0
    assert max(ages) > 0.5 and min(sigmas) > 0.0
    assert unknown_heading > 0 and unknown_v > 0


def test_a_robot_behind_a_hub_is_not_seen(field):
    from pwrdrive.dash_sim.perception import _blocked

    assert _blocked(field, 3.0, 4.0, 6.5, 4.0)
    assert not _blocked(field, 3.0, 2.0, 6.5, 2.2)
