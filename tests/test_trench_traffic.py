"""Human-like robots that fit under the 2026 trenches drive through them, one way at a time."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pwrdrive.learned_driving.arena_config import MAX_ROBOTS
from pwrdrive.learned_driving.geometry import in_passage, robot_gap, structure_gap
from pwrdrive.learned_driving.human_config import OTHER_HALF, game
from pwrdrive.learned_driving.human_kernel import TRENCH_WAYS
from pwrdrive.learned_driving.human_sim import play


def passes(F, pose):
    x, y = pose[..., 0], pose[..., 1]
    inside = np.zeros(x.shape, bool)
    for k in range(len(F.lane)):
        b = F.lane[k]
        inside |= (x >= b[4] + b[8]) & (x <= b[6] - b[8]) & (y >= b[5]) & (y <= b[7])
    return inside, (inside[..., 1:] & ~inside[..., :-1]).sum(-1)


def worst_gaps(F, pose, half):
    wall = pair = 1.0
    for q in range(len(pose)):
        for k in range(0, pose.shape[2], 2):
            for i in range(MAX_ROBOTS):
                a = pose[q, i, k]
                wall = min(wall, structure_gap(F, *a, half[q, i]))
                for j in range(i):
                    pair = min(pair, robot_gap(*a, half[q, i], *pose[q, j, k], half[q, j]))
    return wall, pair


def test_only_fields_with_trenches_get_ways_through_them():
    g = game("2026")
    assert len(g.ways.lane) == 4 and len(g.ways.nav) == 2 * TRENCH_WAYS
    assert np.array_equal(g.ways.lane, g.field.arrays.lane)
    for b in g.ways.lane:
        assert b[3] - b[1] > 0.2
        mid = (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))
        assert structure_gap(g.field.arrays, *mid, 0.0, OTHER_HALF) > 0.03
    for name in ("2022", "2023", "2024", "2025"):
        ways = game(name).ways
        assert len(ways.lane) == 0 and len(ways.nav) == TRENCH_WAYS


@pytest.fixture(scope="module")
def matches():
    return {fits: play("2026", 12, 31, threads=4, trench_capable=fits) for fits in (True, False)}


def test_robots_that_fit_drive_through_the_trenches_and_the_others_do_not(matches):
    F = game("2026").field.arrays
    _, through = passes(F, matches[True]["pose"])
    _, around = passes(F, matches[False]["pose"])
    assert through.sum(1).mean() > 8
    assert (through > 0).mean() > 0.5
    assert around.sum(1).mean() < 0.25 * through.sum(1).mean()


def test_in_a_trench_they_stay_square_and_out_of_the_structures(matches):
    F = game("2026").field.arrays
    played = matches[True]
    inside, _ = passes(F, played["pose"])
    yaw = played["pose"][..., 2][inside]
    off = np.abs((yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4)
    assert np.percentile(off, 95) < 0.2
    wall, pair = worst_gaps(F, played["pose"][:, :, 160::3], played["half"])
    assert wall > -0.03 and pair > -0.03


def test_robots_shuttling_through_one_trench_take_turns_without_overlap():
    g = game("2026")
    F = g.field.arrays
    mid = 0.5 * (F.lane[0, 1] + F.lane[0, 3])
    trips = np.array([[(2.6, mid, 0.0), (6.6, mid, 0.0)] * 20], float)
    played = play("2026", 4, 99, threads=4, itineraries=trips)
    _, through = passes(F, played["pose"])
    assert (through >= 3).mean() > 0.8 and through.mean() > 8
    wall, pair = worst_gaps(F, played["pose"], played["half"])
    assert wall > -0.03 and pair > -0.03
    x, y = played["pose"][..., 0], played["pose"][..., 1]
    for q in range(len(x)):
        for k in range(x.shape[2]):
            for lane in range(len(F.lane)):
                there = [
                    i for i in range(MAX_ROBOTS) if in_passage(F, lane, x[q, i, k], y[q, i, k])
                ]
                if len(there) > 1:
                    along = sorted(x[q, i, k] for i in there)
                    assert min(np.diff(along)) > 2 * 0.40 - 0.03
