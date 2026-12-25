"""What self-driving and the shooter have in compiled code answers as the plain version does."""

from __future__ import annotations

import heapq
import math

import numpy as np
import pytest

from pwrdrive.config import load_config
from pwrdrive.core import aiming
from pwrdrive.core.ballistics import G
from pwrdrive.core.passing import HUB_KEEP, SHORTEST
from pwrdrive.core.sim import Sim
from pwrdrive.fsd import lookahead as la
from pwrdrive.fsd.field_map import CELL, FieldMap, _add_robots, njit
from pwrdrive.fsd.pilot import Pilot
from pwrdrive.fsd.rig import CONFIG


@pytest.fixture(scope="module")
def pilot():
    config = load_config(CONFIG)
    return Pilot(config, FieldMap(Sim(config).model), 0)


@njit
def with_a_heap(cost, gi, gj):
    nx, ny = cost.shape
    dist = np.full((nx, ny), np.inf)
    dist[gi, gj] = 0.0
    heap = [(0.0, gi, gj)]
    while heap:
        d, i, j = heapq.heappop(heap)
        if d > dist[i, j]:
            continue
        for di in range(-1, 2):
            for dj in range(-1, 2):
                a, b = i + di, j + dj
                if (di == 0 and dj == 0) or a < 0 or b < 0 or a >= nx or b >= ny:
                    continue
                if not np.isfinite(cost[a, b]):
                    continue
                if di and dj and not (np.isfinite(cost[i, b]) and np.isfinite(cost[a, j])):
                    continue
                prices = min(cost[i, j], 1e3) + min(cost[a, b], 1e3)
                to = d + CELL * math.hypot(di, dj) * 0.5 * prices
                if to < dist[a, b]:
                    dist[a, b] = to
                    heapq.heappush(heap, (to, a, b))
    return dist


def crowd(rng, n=5):
    return np.column_stack((rng.uniform(0, 16.5, n), rng.uniform(0, 8, n),
                            rng.uniform(-3, 3, (n, 2))))  # fmt: skip


def test_route_distances(pilot):
    rng, f = np.random.default_rng(0), pilot.field
    for k in range(60):
        x, y = rng.uniform((0.5, 0.5), (16.0, 7.5))
        cost = f.with_robots(crowd(rng), x, y) if k % 4 else f.static
        assert np.array_equal(f.distances(x, y, cost), with_a_heap(cost, *f.cell(x, y)))


def test_no_robots_at_all_need_no_code_of_their_own(pilot):
    f, some = pilot.field, np.ones((3, 5))[:, [0, 1, 3, 4]]
    f.with_robots(some, 8.0, 4.0)
    ready = len(_add_robots.signatures)
    f.with_robots(some[:0], 8.0, 4.0)
    assert len(_add_robots.signatures) == ready


def full_cost(track, want, last, cmd, grid, robots, clear0, robot0):
    cost = 0.0
    for x, y, yaw, way, step, weight in want:
        at = track[int(step)]
        dx, dy, turn = at[0] - x, at[1] - y, math.remainder(at[2] - yaw, math.tau)
        along = dx * math.cos(way) + dy * math.sin(way)
        across = dy * math.cos(way) - dx * math.sin(way)
        cost += 4.0 * along**2 + 12.0 * across**2 + weight * turn**2
    low = min(la._outline_clear(grid, la.OUTLINE, *at[:3]) for at in track[1::3])
    near = min(la._robots_clear(robots, *track[k, :3], (k + 1) * la.STEP_S)
               for k in range(1, len(track), 3))  # fmt: skip
    end = la._outline_clear(grid, la.OUTLINE, *track[-1, :3])
    cost += 40.0 * max(la.MARGIN - low, 0.0) ** 2 + 4.0 * max(la.MARGIN - end, 0.0)
    cost += 60.0 * max(min(0.05, clear0 - 0.005) - low, 0.0)
    cost += 4.0 * max(la.ROBOT_MARGIN - near, 0.0) ** 2
    cost += 15.0 * max(min(0.05, robot0 - 0.01) - near, 0.0)
    return cost + ((cmd - last) ** 2) @ (0.004, 0.004, 0.001)


def test_the_command_chosen_is_the_cheapest(pilot):
    rng, grid = np.random.default_rng(1), pilot.field.near
    for k in range(150):
        pose = rng.uniform((0.5, 0.5, -3.1), (16.0, 7.5, 3.1))
        vel, wheels = rng.uniform(-2.0, 2.0, 3), rng.uniform(-3.1, 3.1, 4)
        last, base = vel + rng.normal(0, 0.3, 3), vel + rng.normal(0, 0.5, 3)
        others = pose[:2] + rng.uniform(-2, 2, (3, 2))
        robots = np.column_stack((others, rng.uniform(-3, 3, (3, 3))))
        want = np.array([(*(pose + base * t), math.atan2(base[1], base[0]), round(t * 50) - 1, 0.35)
                         for t in (0.2, 0.32, 0.44)])  # fmt: skip
        cands = la.candidates(base, last, 3.5)
        clear0 = la._outline_clear(grid, la.OUTLINE, *pose)
        robot0 = la._robots_clear(robots, *pose, 0.0)
        costs = [full_cost(la.roll(wheels, pose, vel, last, c, la.STEPS), want, last, c, grid,
                           robots, clear0, robot0) for c in cands]  # fmt: skip
        got = la.choose(cands, want, wheels, pose, vel, last, grid, la.OUTLINE, robots)
        assert costs[got] == pytest.approx(min(costs), rel=1e-12), k


def solved(near, far, firm, dx, dy, vx, vy, rise, up, radius):
    def off(at):
        across = at * math.sqrt(G / (2.0 * (at * aiming._TAN - rise)))
        climb = across * aiming._TAN
        t = (climb + math.sqrt(max(climb * climb - 2.0 * G * up, 0.0))) / G
        px, py = dx - vx * t, dy - vy * t
        return math.hypot(px, py) - radius - across * t, t, math.atan2(py, px)

    def reaching(past, far):
        if off(near)[0] <= -past:
            return near
        if off(far)[0] >= -past:
            return far
        low = near
        for _ in range(24):
            mid = 0.5 * (low + far)
            low, far = (mid, far) if off(mid)[0] > -past else (low, mid)
        return mid

    best = reaching(0.0, far)
    if up > 0.0 and best < firm:
        best = max(best, reaching(aiming.PAST, firm))
    short, t, azimuth = off(best)
    return best, azimuth, t, short


def test_the_range_a_shot_is_set_for():
    rng = np.random.default_rng(2)
    for _ in range(2000):
        rise = rng.uniform(0.1, 1.5)
        near = aiming._topping_out(aiming.SOFTEST, rise)
        asked = (near, near + rng.uniform(0.0, 8.0), aiming._topping_out(aiming.FIRM, rise),
                 *rng.uniform(-8, 8, 2), *rng.uniform(-4, 4, 2), rise,
                 rng.choice((rise, -0.4)), 0.13)  # fmt: skip
        assert aiming._best(*asked) == pytest.approx(solved(*asked), rel=1e-12, abs=1e-12)


def test_where_a_pass_comes_down(pilot):
    rng, g = np.random.default_rng(3), pilot.goals

    def clear(arc):
        for x0, y0, x1, y1 in g.hubs:
            low, high = (x0 - HUB_KEEP, y0 - HUB_KEEP), (x1 + HUB_KEEP, y1 + HUB_KEEP)
            if ((arc > low) & (arc < high)).all(axis=1).any():
                return False
        return True

    seen = set()
    for k in range(1500):
        x, y = map(float, rng.uniform((0.0, 0.0), (g.length, g.width)))
        if k % 10 == 0:
            y = g._spots(y)[k % 20 // 10][1]
        there = [to for to in g._spots(y) if math.dist(to, (x, y)) >= SHORTEST
                 and clear(np.linspace((x, y), to, 40))]  # fmt: skip
        assert g.landing(x, y) == (there[0] if there else None)
        seen.add(g.landing(x, y))
    assert len(seen) == 3
