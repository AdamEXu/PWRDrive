"""The strategist's offense targets: lanes priced by the wait in them, covered targets given up,
taps only moved beside, and the match and dashboard simulators using it."""

import math

import numpy as np
import pytest

from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving import defense_eval as de
from pwrdrive.learned_driving import targets as tg
from pwrdrive.learned_driving.arena_config import MAX_ROBOTS
from pwrdrive.learned_driving.field import NAV_MAX, REPO_ROOT, load_field
from pwrdrive.learned_driving.geometry import keepout_gap, njit, route, route_table

PLAN = REPO_ROOT / "assets" / "field" / "rebuilt_2026_plan.toml"
LOW, HIGH = 0, 1  # blue's trench lanes, low and high y
IN_LOW = (4.6, 0.64)
START = (7.0, 1.0)
BEHIND_LOW, BEHIND_HIGH = (2.5, 1.5), (2.5, 6.5)
ELSEWHERE = (9.5, 7.0)  # 6.5 m from START with no trench on the way


@pytest.fixture(scope="module")
def field():
    F = load_field(PLAN).arrays
    return F, tg.lane_tables(F)


def robots(*others, at=START):
    """Our robot at `at` and the others as (x, y, vx, vy), all of half size 0.45."""
    S = np.zeros(1, ak.WORLD)
    w = S[0]
    w["n"], w["half"][:] = 1 + len(others), 0.45
    w["x"][0], w["y"][0] = at
    for j, (x, y, vx, vy) in enumerate(others, 1):
        w["x"][j], w["y"][j], w["vx"][j], w["vy"][j] = x, y, vx, vy
    return S


@njit
def _choose(S, F, D, T, cand, n, waits, cost):
    return tg.choose(F, D, T, S[0], cand, n, waits, cost)


@njit
def _instead(S, F, D, T, cand, n, waits, cost):
    return tg.instead(F, D, T, S[0], cand, n, waits, cost)


@njit
def _waits(S, F, T, waits):
    tg.lane_waits(F, T, S[0], waits)


@njit
def _timer(S, T, st, t, x, y):
    return tg.cover_timer(T, st, t, S[0], x, y)


def pick(field, S, *spots, **config):
    F, D = field
    cand = np.array([(x, y, 0.0, v) for x, y, v in spots])
    at, why = _choose(S, F, D, tg.params(**config), cand, len(cand), np.zeros(len(F.lane)),
                      np.zeros(len(cand)))  # fmt: skip
    return int(at), int(why)


def test_the_tables_with_no_lane_closed_are_the_routers(field):
    F, D = field
    finite = F.nav_d < 1e8
    np.testing.assert_allclose(D[0][finite], F.nav_d[finite])
    rng = np.random.default_rng(3)
    table = np.empty(NAV_MAX)
    for _ in range(200):
        x0, gx = rng.uniform(0, F.length, 2)
        y0, gy = rng.uniform(0, F.width, 2)
        route_table(F, gx, gy, table)
        cost = route(F, table, x0, y0, gx, gy)[0]
        if cost < 1e8:
            assert tg.masked_cost(F, D, 0, x0, y0, gx, gy) == pytest.approx(cost)
        assert tg.masked_cost(F, D, 15, x0, y0, gx, gy) >= tg.masked_cost(F, D, 0, x0, y0, gx, gy)


def test_closing_the_low_trench_sends_the_route_through_the_high_one(field):
    F, D = field
    low = tg.masked_cost(F, D, 0, *START, *BEHIND_LOW)
    around = tg.masked_cost(F, D, 1 << LOW, *START, *BEHIND_LOW)
    assert around > low + 3.0
    assert tg.masked_cost(F, D, (1 << LOW) | (1 << HIGH), *START, *BEHIND_LOW) >= around


def test_a_robot_standing_in_a_trench_is_waited_for_and_a_moving_one_until_it_is_through(field):
    F, _ = field
    T = tg.params()
    waits = np.zeros(len(F.lane))
    _waits(robots((*IN_LOW, 0.0, 0.0)), F, T, waits)
    assert waits[LOW] == pytest.approx(T[tg.T_STAND])
    assert not waits[1:].any()
    _waits(robots((*IN_LOW, -2.0, 0.0)), F, T, waits)
    b = F.lane[LOW]
    leaving = (IN_LOW[0] - (b[4] - T[tg.T_PAD]) + 0.9) / 2.0
    arriving = (START[0] - (b[6] + T[tg.T_PAD])) / F.route_mps
    assert waits[LOW] == pytest.approx(leaving - arriving)
    _waits(robots((4.6, 4.0, 0.0, 0.0)), F, T, waits)
    assert not waits.any()


def test_a_target_behind_a_busy_trench_gives_way_to_one_of_similar_value(field):
    standing = robots((*IN_LOW, 0.0, 0.0))
    assert pick(field, standing, (*BEHIND_LOW, 30.0), (*ELSEWHERE, 30.0)) == (1, tg.TRENCH)
    assert pick(field, robots(), (*BEHIND_LOW, 30.0), (*ELSEWHERE, 30.0)) == (0, tg.KEPT)
    assert pick(field, standing, (*BEHIND_LOW, 40.0), (*ELSEWHERE, 20.0)) == (0, tg.KEPT)
    assert pick(field, standing, (*BEHIND_LOW, 30.0), (*ELSEWHERE, 30.0), on=0.0) == (0, 0)
    assert pick(field, standing, (*BEHIND_LOW, 30.0), (*ELSEWHERE, 30.0), stand_s=0.5) == (0, 0)
    beyond = robots((*IN_LOW, 0.0, 0.0), at=(4.6, 3.5))
    assert pick(field, beyond, (*ELSEWHERE, 30.0), (*BEHIND_LOW, 30.0)) == (0, tg.KEPT)


def test_a_covered_target_is_given_up_after_a_second():
    T = tg.params()
    st = np.empty(tg.STATE)
    tg.reset(st)
    on = robots((2.5, 1.6, 0.0, 0.0))
    assert not _timer(on, T, st, 10.0, *BEHIND_LOW)
    assert not _timer(on, T, st, 10.5, *BEHIND_LOW)
    assert _timer(on, T, st, 11.0, *BEHIND_LOW)
    assert not _timer(on, T, st, 11.2, 2.5, 2.4)
    assert not _timer(robots(), T, st, 13.0, 2.5, 2.4)


def test_a_covered_target_goes_to_the_nearest_safe_spot_beside_it(field):
    F, D = field
    T = tg.params()
    S = robots((2.5, 1.6, 0.0, 0.0), (2.5, 3.0, 0.0, 0.0))
    cand = np.array([(*BEHIND_LOW, 0.0, 30.0), (*BEHIND_HIGH, 0.0, 30.0)])
    at, why = _instead(S, F, D, T, cand, 2, np.zeros(len(F.lane)), np.zeros(2))
    assert (at, why) == (0, tg.BESIDE)
    x, y = cand[0, :2]
    assert np.isclose(math.hypot(x - BEHIND_LOW[0], y - BEHIND_LOW[1]), tg.STAGE_M).any()
    assert keepout_gap(F, x, y, 0.0, 0.45) >= T[tg.T_CLEARANCE] - 1e-9
    for j in (1, 2):
        gap = math.hypot(S[0]["x"][j] - x, S[0]["y"][j] - y) - math.sqrt(2.0) * 0.9
        assert gap > T[tg.T_ROOM]


def test_reasons_are_short():
    assert tg.explain(tg.KEPT, 0.0) == ""
    assert tg.explain(tg.TRENCH, 0.0) == "another target: its trench is busy"
    assert tg.explain(tg.TAP, 1.43) == "tap moved 1.4 m: a robot on it"
    assert all(len(r) < 40 for r in tg.REASONS)


@pytest.fixture(scope="module")
def matches():
    return {on: de.play_arm("2026", "strategist", 24, 11, targets={"on": on}) for on in (0.0, 1.0)}


def test_in_matches_targets_change_only_with_the_choice_on(matches):
    changed = matches[1.0][:, de.O_TARGETS + 1 : de.O_TARGETS + len(tg.REASONS)].sum()
    assert changed > 0
    assert not matches[0.0][:, de.O_TARGETS : de.O_TARGETS + len(tg.REASONS)].any()
    assert (matches[1.0][:, :MAX_ROBOTS] != matches[0.0][:, :MAX_ROBOTS]).any()


def test_a_covered_tap_is_waited_for_beside_it_and_the_reason_says_so():
    from pwrdrive.dash_sim.strategy import Strategy
    from pwrdrive.dash_sim.world import DEFAULT_DRIVER, Mode, SimWorld

    if not DEFAULT_DRIVER.exists():
        pytest.skip("driver.npz is missing")
    w = SimWorld("2026", seed=3)
    w.set_mode(Mode.FSD)
    x0, y0, *_ = w.pose()
    x, y = w.adjust(x0 + 2.5 * math.copysign(1.0, 8.27 - x0), y0)
    w.trip_to(x, y, None)
    w.park(1, x, y)
    for _ in range(2 * w.dt_ticks):
        w.step()
    code, moved = w.target_reason
    assert code == tg.TAP and moved >= tg.STAGE_M[0] - 1e-6
    decision = Strategy(w, 3).step(0, True, False, None)
    assert decision["mode"] == "errand"
    assert decision["reason"] == f"on an errand; tap moved {moved:.1f} m: a robot on it"
    assert (w.trip[0], w.trip[1]) == (x, y)
