import math

import numpy as np
import pytest

from pwrdrive.learned_driving.arena_config import ArenaConfig
from pwrdrive.learned_driving.arena_kernel import find_route, route_between
from pwrdrive.learned_driving.field import OUR_HALF, load_field
from pwrdrive.learned_driving.geometry import keepout_gap, route, route_table
from pwrdrive.learned_driving.human_config import HUMAN_ROUTING, game

SEASONS = ("2026_v2", "2026")
SIDES = ("blue", "red")
WALL_TO_POSTS, LOW, HIGH = 1.1048, 3.2977, 4.1932  # blue
MID = 0.5 * (LOW + HIGH)


def way_to(F, x, y, gx, gy):
    """The corners of the route the driver is shown from (x, y) to a goal."""
    table, points = np.empty(F.nav.shape[0]), [(x, y)]
    route_table(F, gx, gy, table)
    while len(points) < 12:
        _, x, y = route(F, table, x, y, gx, gy)
        points.append((x, y))
        if x == gx and y == gy:
            break
    return np.array(points)


def field(season, **options):
    path = game(season).field_path
    arena = ArenaConfig(field_path=path, human_game=season)
    return load_field(path, **{**arena.field_options, **options}).arrays


FIELDS = {s: field(s) for s in SEASONS}
BEFORE = field("2026_v2", gaps=False)


def turned(F, side, x, y):
    return (x, y) if side == "blue" else (F.length - x, F.width - y)


def way(F, side, start, goal):
    out = way_to(F, *turned(F, side, *start), *turned(F, side, *goal))
    return out if side == "blue" else np.array([F.length, F.width]) - out


def crosses(points):
    for (x0, y0), (x1, y1) in zip(points[:-1], points[1:], strict=True):
        between = (y0 - MID) * (y1 - MID) < 0.0
        if between and x0 + (MID - y0) / (y1 - y0) * (x1 - x0) < WALL_TO_POSTS:
            return True
    return False


def beside_tower(F):
    spots = [(x, y) for x in np.arange(0.56, 1.8, 0.12) for y in np.arange(1.3, 6.3, 0.17)]
    return [p for p in spots if keepout_gap(F, *p, 0.0, OUR_HALF) >= 0.10]


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("season", SEASONS)
def test_no_route_passes_behind_the_tower(season, side):
    F = FIELDS[season]
    goals = beside_tower(F)
    starts = [(x, y) for x in np.arange(0.48, 1.0, 0.09) for y in np.arange(4.2, 5.4, 0.06)]
    starts += [(x, 2 * MID - y) for x, y in starts] + goals
    for start in starts:
        for goal in goals[::3]:
            points = way(F, side, start, goal)
            assert not crosses(points), (start, goal)
            assert points[-1] == pytest.approx(goal), (start, goal)


@pytest.mark.parametrize("side", SIDES)
def test_seed_1002188_goes_round_the_front(side):
    start, goal = (0.66, 4.5), (0.66, 2.49)
    assert crosses(way(BEFORE, side, start, goal))
    points = way(FIELDS["2026_v2"], side, start, goal)
    assert not crosses(points)
    assert points[:, 0].max() > WALL_TO_POSTS + OUR_HALF


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("y", [LOW, 3.6, 3.74, 3.75, 3.9, HIGH, 4.6])
@pytest.mark.parametrize("goal", [(3.0, 2.0), (0.64, 5.2), (0.64, 2.3), (8.0, 4.0), (2.5, 3.75)])
def test_a_robot_in_the_gap_is_led_straight_out_of_the_nearer_end(side, y, goal):
    F = FIELDS["2026_v2"]
    points = way(F, side, (0.52, y), goal)
    assert not crosses(points)
    assert points[-1] == pytest.approx(goal)
    up = 1.0 if y >= MID else -1.0
    assert (points[1][1] - y) * up > 0.0
    for t in np.linspace(0.0, 1.0, 50):
        x, at = points[0] + t * (points[1] - points[0])
        assert keepout_gap(F, *turned(F, side, x, at), 0.0, OUR_HALF) > 0.0


@pytest.mark.parametrize("side", SIDES)
def test_the_way_round_standing_robots_leaves_the_gap_too(side):
    F = FIELDS["2026_v2"]
    start, goal = turned(F, side, 0.52, 3.9), turned(F, side, 0.64, 2.3)
    robot = turned(F, side, 2.6, 5.6)
    cost, x, y = route_between(F, *start, *goal, *np.array(robot)[:, None], np.array([0.9]))
    plain = find_route(F, *start, *goal)
    assert cost < 1e8 and plain[0] < 1e8
    for at in ((x, y), plain[1:]):
        ox, oy = turned(F, side, *at)
        assert ox < WALL_TO_POSTS - OUR_HALF and oy > HIGH + OUR_HALF


def test_only_routes_know_of_the_gap():
    F = FIELDS["2026_v2"]
    assert len(F.gap) == 2 and len(BEFORE.gap) == len(FIELDS["2026"].gap) == 0
    for name in F._fields:
        if name != "gap":
            assert np.array_equal(getattr(F, name), getattr(BEFORE, name)), name
    assert HUMAN_ROUTING["gaps"] is False


def test_other_routes_are_unchanged():
    F, rng = FIELDS["2026_v2"], np.random.default_rng(0)
    spots = rng.uniform((0.1, 0.1), (F.length - 0.1, F.width - 0.1), (400, 2))
    own = np.where(spots[:, :1] > F.length / 2, (F.length, F.width) - spots, spots)
    away = (own[:, 0] > WALL_TO_POSTS + 0.1) | (abs(own[:, 1] - MID) > 1.2)
    spots = [p for p in spots[away] if keepout_gap(F, *p, 0.0, 0.0) > 0.0]
    for a, b in zip(spots[:-1], spots[1:], strict=True):
        assert np.array_equal(way_to(F, *a, *b), way_to(BEFORE, *a, *b))
        assert math.isclose(find_route(F, *a, *b)[0], find_route(BEFORE, *a, *b)[0])
