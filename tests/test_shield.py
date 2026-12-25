from dataclasses import replace

import numpy as np
import pytest

from pwrdrive.learned_driving.arena import ArenaEnv
from pwrdrive.learned_driving.arena_config import (
    MAX_ROBOTS,
    ArenaConfig,
    ArenaRandomization,
    Lineup,
)
from pwrdrive.learned_driving.arena_kernel import OBS_HINT, OBS_PAST, OBS_TRACKS
from pwrdrive.learned_driving.config import Outcome, seeds_for
from pwrdrive.learned_driving.geometry import in_lane_box
from pwrdrive.learned_driving.human_config import game
from pwrdrive.learned_driving.human_population import V3
from pwrdrive.learned_driving.kernel import (
    OBS_GAP,
    OBS_LIMITS,
    OBS_POS,
    OBS_PREV,
    OBS_TIME,
    OBS_VEL,
    VEL_SCALE,
)
from pwrdrive.learned_driving.shield import (
    LEGACY,
    LIGHT,
    PARTNER_HARD_MPS,
    Intervention,
    Shield,
    ShieldConfig,
    _body,
    _protected,
    _square_yaw,
    closing_speed,
    config_for,
    hard_partner_hit,
)

N = 48


@pytest.fixture(scope="module")
def env():
    """Commands up to 200 ms late, the delay the filter assumes at most."""
    rand = replace(ArenaRandomization(), command_jitter=(0, 0))
    config = ArenaConfig(field_path=game("2026").field_path, randomization=rand)
    return ArenaEnv(N, config, split="validation", autoreset=False, threads=2)


def start(env):
    return env.reset(seeds=seeds_for("validation", Lineup.EMPTY, N), lineups=Lineup.EMPTY)


def ram(env, heading: float, shield: Shield | None) -> np.ndarray:
    """Full speed one way until something stops it; the outcomes."""
    obs = start(env)
    actions = np.zeros((N, MAX_ROBOTS, 3), np.float32)
    want = np.tile(np.float32([np.cos(heading), np.sin(heading), 0.0]), (N, 1))
    for _ in range(60):
        active = env.state["outcome"] == 0
        actions[:, 0] = want if shield is None else shield.filter(obs[:, 0], want, active)[0]
        obs, *_ = env.step(actions)
    return env.state["outcome"].copy()


@pytest.mark.parametrize("heading", [0.0, np.pi / 2, -2.5])
def test_a_driver_that_rams_structures_crashes_only_without_the_filter(env, heading):
    bare = ram(env, heading, None)
    shielded = ram(env, heading, Shield(env.field.arrays))
    assert (bare == Outcome.HIT_STRUCTURE).mean() > 0.5
    assert (shielded == Outcome.HIT_STRUCTURE).sum() == 0


def open_space(env) -> np.ndarray:
    obs = start(env)[:, 0].copy()
    free = obs[obs[:, OBS_GAP] >= 1.0]
    assert len(free) > 3
    return free


def moving(obs: np.ndarray, speed: float) -> np.ndarray:
    """At `speed` m/s along +x, as the commands still on their way say."""
    o = obs.copy()
    vmax = o[:, OBS_LIMITS] * VEL_SCALE
    o[:, OBS_VEL], o[:, OBS_VEL + 1] = speed / VEL_SCALE, 0.0
    o[:, OBS_PREV] = speed / vmax
    for k in range(3):
        o[:, OBS_PAST + 6 * k], o[:, OBS_PAST + 6 * k + 3] = speed / VEL_SCALE, speed / vmax
    return o


def test_free_driving_is_left_alone(env):
    obs = moving(open_space(env), 1.0)
    field = env.field.arrays
    obs = obs[[not near_a_passage(field, o) for o in obs]]
    want = obs[:, OBS_PREV : OBS_PREV + 3].copy()
    out, kinds = Shield(env.field.arrays).filter(obs, want)
    assert (kinds == Intervention.NONE).all()
    np.testing.assert_allclose(out, want, atol=1e-6)


def near_a_passage(field, o) -> bool:
    """Where the filter turns our robot square to a passage it is about to drive through."""
    x, y = o[OBS_POS] * field.length, o[OBS_POS + 1] * field.width
    ahead = ShieldConfig().lane_look_s * o[OBS_VEL] * VEL_SCALE
    lanes = range(len(field.lane))
    return any(in_lane_box(field, k, px, y) for k in lanes for px in (x, x + ahead))


def robot_ahead(obs: np.ndarray, metres: float, still_s=0.0, foe=False, pin=0.0) -> np.ndarray:
    o = obs.copy()
    q = OBS_TRACKS
    o[:, q : q + 19] = 0.0
    o[:, q], o[:, q + 1] = 1.0, metres / 5.0
    o[:, q + 9], o[:, q + 12], o[:, q + 18] = 0.5 * still_s, float(foe), pin
    return o


def test_robots_are_no_reason_to_step_in_unless_asked_or_a_foul_is_likely(env):
    obs = moving(open_space(env), 3.0)
    want = obs[:, OBS_PREV : OBS_PREV + 3].copy()
    field = env.field.arrays

    def kinds(o, **kw):
        return Shield(field, ShieldConfig(**kw)).filter(o, want)[1]

    alone = kinds(robot_ahead(obs, 30.0))
    free = alone == Intervention.NONE
    assert free.sum() >= 3
    np.testing.assert_array_equal(kinds(robot_ahead(obs, 1.8, still_s=2.0, foe=True)), alone)
    np.testing.assert_array_equal(kinds(robot_ahead(obs, 1.8, foe=True)), alone)
    assert (kinds(robot_ahead(obs, 1.8, still_s=2.0, foe=True), avoid_parked=True)[free] != 0).all()
    assert (kinds(robot_ahead(obs, 1.8, foe=True, pin=0.8))[free] != 0).all()


def test_protected_zones_follow_the_game_file():
    g = game("2025")
    shield = Shield(g.field.arrays, rules=g.rules, mirrored=g.mirrored)
    P, length = shield.params, g.field.arrays.length
    reef_red = (length - 4.489, 4.026)
    assert _protected(P, reef_red[0] - 1.0, reef_red[1], 0.46, *reef_red, 0.46)
    assert not _protected(P, 4.489 - 1.0, 4.026, 0.46, 4.489, 4.026, 0.46)
    assert not _protected(P, 6.0, 1.0, 0.46, 7.0, 1.0, 0.46)


def test_a_rollout_uses_its_own_state(env):
    obs = moving(open_space(env), 3.0)
    want = obs[:, OBS_PREV : OBS_PREV + 3].copy()
    shield = Shield(env.field.arrays)
    shield.filter(obs, want)
    own = shield.states.copy()
    other = own.copy()
    first = shield.filter(robot_ahead(obs, 1.8, foe=True, pin=0.8), want, states=other)
    assert shield.states.tobytes() == own.tobytes()
    assert other.tobytes() != own.tobytes()
    again = shield.filter(robot_ahead(obs, 1.8, foe=True, pin=0.8), want, states=own.copy())
    np.testing.assert_array_equal(first[0], again[0])


def idle(env, config: ShieldConfig, seconds: float = 15.0):
    """A driver that never moves, behind the filter; the outcomes and the share of decisions the
    filter drove."""
    obs = start(env)
    shield = Shield(env.field.arrays, config)
    actions = np.zeros((N, MAX_ROBOTS, 3), np.float32)
    stepped = []
    for _ in range(round(seconds / env.spec.decision_dt)):
        active = env.state["outcome"] == 0
        actions[:, 0], kinds = shield.filter(obs[:, 0], np.zeros((N, 3), np.float32), active)
        stepped.append(kinds[active] != Intervention.NONE)
        obs, *_ = env.step(actions)
    return env.state["outcome"].copy(), np.concatenate(stepped).mean()


def test_a_driver_that_gets_no_nearer_is_driven_to_its_target(env):
    legacy, _ = idle(env, LEGACY)
    driven, share = idle(env, ShieldConfig())
    assert (legacy == Outcome.ARRIVED).sum() == 0
    # With bumps closed to our robot most of these trips run through a trench, and the misses
    # are trench trips that run out of time, most of them within 0.3 m of the target.
    assert (driven == Outcome.ARRIVED).mean() > 0.7
    assert (driven == Outcome.HIT_STRUCTURE).sum() == 0
    assert share > 0.3


def test_the_square_heading_is_the_nearest_one_along_the_nearest_edge(env):
    field = env.field.arrays
    obs = start(env)[:, 0].astype(np.float64)
    for o in obs[:8]:
        b = _body(field, o)
        square, edge = _square_yaw(field, b)
        x0, y0, x1, y1 = field.edges[edge]
        along = np.arctan2(y1 - y0, x1 - x0)
        assert abs(np.sin(2.0 * (square - along))) < 1e-9
        assert abs(np.arctan2(np.sin(square - b.yaw), np.cos(square - b.yaw))) <= np.pi / 4 + 1e-9


def test_the_barrier_alternative_slows_toward_a_wall(env):
    shield = Shield(env.field.arrays, barrier=True)
    bare = ram(env, 0.0, None)
    limited = ram(env, 0.0, shield)
    assert (limited == Outcome.HIT_STRUCTURE).mean() < (bare == Outcome.HIT_STRUCTURE).mean()


def test_closing_speed_is_along_the_line_between_the_centres():
    assert closing_speed(1.0, 0.0, 1.5, 0.0, 0.5, 0.0) == pytest.approx(1.0)
    assert closing_speed(1.0, 1.0, 1.0, 0.0, 0.0, 0.0) == pytest.approx(np.sqrt(0.5))
    assert closing_speed(1.0, 0.0, 0.0, 3.0, 0.0, 0.0) == pytest.approx(0.0)
    assert closing_speed(1.0, 0.0, -1.0, 0.0, 0.0, 0.0) == pytest.approx(-1.0)


@pytest.mark.parametrize(("closing", "hard"), [(0.99, False), (1.01, True)])
def test_a_partner_hit_counts_only_above_the_limit(closing, hard):
    assert hard_partner_hit(0.0, closing, closing, PARTNER_HARD_MPS) == hard
    assert not hard_partner_hit(0.0, closing, -0.1, PARTNER_HARD_MPS)
    assert not hard_partner_hit(0.1, closing, closing, PARTNER_HARD_MPS)


def test_a_partner_ahead_matters_only_for_a_hard_hit(env):
    field = env.field.arrays

    def kinds(o, want):
        return Shield(field).filter(o, want)[1]

    fast = moving(open_space(env), 3.5)
    want = fast[:, OBS_PREV : OBS_PREV + 3].copy()
    free = kinds(robot_ahead(fast, 30.0), want) == Intervention.NONE
    assert free.sum() >= 3
    assert (kinds(robot_ahead(fast, 1.2), want)[free] != Intervention.NONE).all()
    slow = moving(open_space(env), 0.4)
    want = slow[:, OBS_PREV : OBS_PREV + 3].copy()
    np.testing.assert_array_equal(kinds(robot_ahead(slow, 1.2), want),
                                  kinds(robot_ahead(slow, 30.0), want))  # fmt: skip


def test_a_driver_trained_against_the_filter_gets_the_light_one():
    assert config_for(V3.parent / "v5" / "driver.npz") is LIGHT
    assert config_for(V3 / "driver.npz") == ShieldConfig()


def test_the_light_filter_still_drives_an_idle_driver_to_its_target(env):
    driven, _ = idle(env, LIGHT)
    assert (driven == Outcome.ARRIVED).mean() > 0.7
    assert (driven == Outcome.HIT_STRUCTURE).sum() == 0


def test_the_light_filter_leaves_the_drivers_turning_alone_near_a_passage(env):
    field = env.field.arrays
    obs = moving(start(env)[:, 0].copy(), 1.0)
    obs = obs[[near_a_passage(field, o) for o in obs]]
    assert len(obs) > 0
    want = obs[:, OBS_PREV : OBS_PREV + 3].copy()
    want[:, 2] = 0.5
    squared, _ = Shield(field).filter(obs, want)
    left, kinds = Shield(field, LIGHT).filter(obs, want)
    assert (np.abs(squared[:, 2] - want[:, 2]) > 1e-3).any()
    free = kinds == Intervention.NONE
    assert free.any()
    np.testing.assert_allclose(left[free], want[free], atol=1e-6)


def test_a_partner_driving_into_us_is_no_reason_for_the_light_filter_to_step_in(env):
    slow = moving(open_space(env), 0.4)
    want = slow[:, OBS_PREV : OBS_PREV + 3].copy()
    o = robot_ahead(slow, 1.2)
    o[:, OBS_TRACKS + 5] = -3.0 / VEL_SCALE
    field = env.field.arrays
    alone = Shield(field, LIGHT).filter(robot_ahead(slow, 30.0), want)[1]
    free = alone == Intervention.NONE
    assert free.sum() >= 3
    assert (Shield(field).filter(o, want)[1][free] != Intervention.NONE).all()
    np.testing.assert_array_equal(Shield(field, LIGHT).filter(o, want)[1], alone)


def test_the_light_filter_hands_back_once_the_drivers_own_command_is_safe(env):
    obs = open_space(env)
    far = obs[:, OBS_HINT + 3] * 10.0 > 2.0 * LIGHT.finish_path
    obs = obs[far]
    assert len(obs) > 0
    obs[:, OBS_TIME] = 0.5
    want = np.zeros((len(obs), 3), np.float32)
    want[:, :2] = 0.3 * obs[:, OBS_HINT : OBS_HINT + 2]
    shield = Shield(env.field.arrays, replace(LIGHT, planner_stall_s=0.0))
    shield.filter(obs, want)
    shield.states["escalated"] = 1e-9
    held = []
    for _ in range(round(3.0 / shield.params.period)):
        shield.filter(obs, want)
        held.append(shield.states["escalated"] > 0.0)
    held = np.array(held)
    assert held[: round(LIGHT.fallback_s / shield.params.period) - 1].all()
    assert not held[-1].any()
