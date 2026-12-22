"""Arena: contact physics, pin counting, crashes, roles, delay, opponents, held-out guards."""

from __future__ import annotations

import math
from dataclasses import replace

import numba as nb
import numpy as np
import pytest

from pwrdrive.learned_driving import DriveEnv, Scenario, config, seeds_for
from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving import contact as ct
from pwrdrive.learned_driving.arena import ArenaEnv, LegacyObserver, OpponentPool
from pwrdrive.learned_driving.arena_config import (
    CMD_QUEUE,
    HELD_OUT_BEHAVIOURS,
    MAX_ROBOTS,
    ArenaConfig,
    ArenaRandomization,
    ArenaReward,
    Behaviour,
    Lineup,
    Role,
)
from pwrdrive.learned_driving.arena_eval import run_legacy, run_worlds, summarize
from pwrdrive.learned_driving.baseline import Baseline, _route_around
from pwrdrive.learned_driving.config import SEED_RANGES, Outcome
from pwrdrive.learned_driving.evaluate import run_episodes
from pwrdrive.learned_driving.geometry import robot_gap, route, route_table, structure_gap
from pwrdrive.learned_driving.kernel import (
    OBS_LIMITS,
    OBS_OTHERS,
    OBS_SIZE,
    OBS_TARGET,
    OBS_TARGET_YAW,
    OBS_TIME,
)

HALF = 0.4572
NOMINAL = replace(
    ArenaConfig(), randomization=ArenaRandomization.nominal(), other_half_size=(HALF, HALF)
)
STILL = np.zeros((1, MAX_ROBOTS, 3), np.float32)


@nb.njit(error_model="numpy")
def _settle(S, F, K):
    w = S[0]
    route_table(F, w.tx[0], w.ty[0], w.table[0])
    w.path[0], w.wx[0], w.wy[0] = route(F, w.table[0], w.x[0], w.y[0], w.tx[0], w.ty[0])
    for i in range(w.n):
        ak.sense(w, K, i, True)


def stage(poses, config=NOMINAL, lineup=Lineup.DUEL):
    """One world with robots put exactly where the test wants them: robot 0 the driver, robot 1
    its opponent, and the target far down the bottom lane."""
    env = ArenaEnv(1, config, autoreset=False, threads=1)
    env.reset(0, lineups=lineup)
    w = env.state[0]
    for i, (x, y, yaw) in enumerate(poses):
        w["x"][i], w["y"][i], w["yaw"][i] = x, y, yaw
        w["az"][i] = 0.0
    w["n"] = len(poses)
    w["tx"][0], w["ty"][0], w["tyaw"][0] = 15.0, 1.2, 0.0
    _settle(env.state, env.field.arrays, env._k)
    return env, w


def drive(env, steps, **actions):
    """Constant actions by robot, as r0=(vx, vy, w), r1=..."""
    a = STILL.copy()
    for name, v in actions.items():
        a[0, int(name[1:])] = v
    total = np.zeros(MAX_ROBOTS)
    for _ in range(steps):
        out = env.step(a)
        total += out[1][0]
    return total, out


# --- contact physics ------------------------------------------------------------------


@nb.njit
def _solve(x, y, yaw, vx, vy, w, half, mass, moi, friction):
    n = len(x)
    cs = np.empty(ct.MAX_CONTACTS, ct.CONTACT)
    V, H = np.empty((n, 4, 2)), np.empty((n, 4, 3))
    for i in range(n):
        ct.square(x[i], y[i], yaw[i], half[i], V[i], H[i])
    count = ct.collide(V[0], H[0], 4, V[1], H[1], 4, 0, 1, cs, 0)
    ct.solve_contacts(cs, count, 0.02, friction, x, y, vx, vy, w, mass, moi)
    return count


def test_impacts_conserve_momentum_and_never_add_energy():
    rng = np.random.default_rng(0)
    touched = 0
    for _ in range(500):
        yaw = rng.uniform(-math.pi, math.pi, 2)
        half, mass, moi = np.full(2, HALF), rng.uniform(50, 68, 2), rng.uniform(5.2, 8.8, 2)
        a = rng.uniform(-math.pi, math.pi)
        for d in np.arange(1.4, 0.8, -0.01):
            x, y = np.array([0.0, d * math.cos(a)]), np.array([0.0, d * math.sin(a)])
            if robot_gap(x[0], y[0], yaw[0], HALF, x[1], y[1], yaw[1], HALF) < 0.01:
                break
        vx, vy, w = rng.uniform(-4, 4, 2), rng.uniform(-4, 4, 2), rng.uniform(-5, 5, 2)

        def totals(x=x, y=y, vx=vx, vy=vy, w=w, mass=mass, moi=moi):
            p = (mass * vx).sum(), (mass * vy).sum()
            spin = (mass * (x * vy - y * vx) + moi * w).sum()
            return np.array([*p, spin]), 0.5 * (mass * (vx**2 + vy**2) + moi * w**2).sum()

        p0, e0 = totals()
        touched += _solve(x, y, yaw, vx, vy, w, half, mass, moi, 0.4) > 0
        p1, e1 = totals()
        np.testing.assert_allclose(p1, p0, atol=1e-8)
        assert e1 <= e0 + 1e-9
    assert touched > 400


def test_robots_never_sink_into_each_other_or_the_field():
    env = ArenaEnv(300, autoreset=False)
    env.reset(0, lineups=Lineup.MATCH)
    rng = np.random.default_rng(0)
    s, F = env.state, env.field.arrays
    worst_robot = worst_field = 0.0
    speed = 0.0
    for t in range(120):
        if t % 10 == 0:
            a = rng.uniform(-1, 1, (300, MAX_ROBOTS, 3))
        s["outcome"] = s["verdict"] = 0
        env.step(a)
        assert np.isfinite(s["x"]).all()
        speed = max(speed, np.hypot(s["vx"], s["vy"]).max())
        for e in s[:60]:
            for i in range(e["n"]):
                me = e["x"][i], e["y"][i], e["yaw"][i], e["half"][i]
                worst_field = min(worst_field, structure_gap(F, *me))
                for j in range(i):
                    you = e["x"][j], e["y"][j], e["yaw"][j], e["half"][j]
                    worst_robot = min(worst_robot, robot_gap(*me, *you))
    assert worst_robot > -0.03
    assert worst_field > -0.03
    assert speed < 6.0


def test_a_shoved_robot_gives_way_slowly_and_equal_robots_stall():
    """The bounds bracket PWRDrive's MuJoCo robot, which shoves an idle one at 0.25-0.40 m/s."""
    env, w = stage([(6.5, 1.2, 0.0), (8.0, 1.2, 0.0)])
    drive(env, 12, r0=(1, 0, 0))
    x0 = w["x"][1]
    drive(env, 12, r0=(1, 0, 0))
    assert 0.2 < (w["x"][1] - x0) / 0.96 < 0.8
    assert w["x"][1] - w["x"][0] == pytest.approx(2 * HALF, abs=0.01)

    env, w = stage([(6.5, 1.2, 0.0), (8.5, 1.2, math.pi)])
    drive(env, 40, r0=(1, 0, 0), r1=(-1, 0, 0))
    assert abs(w["x"][:2].mean() - 7.5) < 0.1
    assert w["outcome"] == Outcome.RUNNING


def test_mass_and_traction_decide_a_pushing_match():
    def drift(mass=(57.0, 57.0), grip=(1.1, 1.1)):
        env, w = stage([(6.5, 1.2, 0.0), (8.5, 1.2, math.pi)])
        for i in range(2):
            w["plant"][i, 5], w["plant"][i, 6], w["mass"][i] = grip[i], mass[i], mass[i]
            w["plant"][i, 2] = 12.0  # enough motor that the tires are the limit
        drive(env, 25, r0=(1, 0, 0), r1=(-1, 0, 0))
        return w["x"][:2].mean() - 7.5

    assert drift(mass=(68.0, 50.0)) > 0.1
    assert drift(grip=(0.8, 1.2)) < -0.1


def test_contact_costs_by_impact_speed_and_by_who_drove_into_whom():
    def hit(speed, ego=1):
        env, w = stage([(6.5, 1.2, 0.0), (8.0, 1.2, math.pi)])
        w["vx"][0 if ego else 1] = speed if ego else -speed
        w["x"][1] = 6.5 + 2 * HALF + 0.005
        env.step(STILL)
        assert w["outcome"] == Outcome.RUNNING
        assert speed - 0.25 <= w["peak_hit"][0] <= speed
        peak = w["peak_hit"][0]
        assert w["hit_cost"].max() == pytest.approx(r.hit * max(peak - r.free_speed, 0) ** 2)
        return w["hit_cost"][0], w["hit_cost"][1]

    r = ArenaReward()
    light, _ = hit(0.5)
    hard, victim = hit(3.0)
    assert light < 0.04 and hard > 3.0
    assert victim == pytest.approx(r.victim_share * hard, rel=0.01)
    assert hit(3.0, ego=0)[0] == pytest.approx(victim, rel=0.01)


def test_leaning_on_a_robot_is_not_an_impact():
    env, w = stage([(6.5, 1.2, 0.0), (6.5 + 2 * HALF + 0.01, 1.2, 0.0)])
    drive(env, 25, r0=(1, 0, 0))
    assert w["contact_s"][0] > 1.8
    assert w["hit_cost"][0] < 0.05


# --- structures -----------------------------------------------------------------------


def test_touching_a_wall_costs_but_only_driving_into_it_ends_the_episode():
    env, w = stage([(8.0, HALF + 0.02, 0.0)], lineup=Lineup.EMPTY)
    touched, _ = drive(env, 10, r0=(0, -0.1, 0))
    assert w["outcome"] == Outcome.RUNNING
    assert w["structure_s"][0] > 0.5
    assert touched[0] < -10 * 0.08
    assert structure_gap(env.field.arrays, w["x"][0], w["y"][0], w["yaw"][0], HALF) > -0.005

    env, w = stage([(8.0, HALF + 0.8, 0.0)], lineup=Lineup.EMPTY)
    drive(env, 20, r0=(0, -1, 0))
    assert w["outcome"] == Outcome.HIT_STRUCTURE


def test_being_pushed_into_a_wall_does_not_end_the_episode():
    env, w = stage([(8.0, HALF + 0.5, 0.0), (8.0, HALF + 0.5 + 2 * HALF + 0.05, 0.0)])
    w["vy"][1] = -3.5
    drive(env, 10, r1=(0, -1, 0))
    assert w["stouch"][0] < 0.1
    assert w["outcome"] == Outcome.RUNNING


# --- pins -----------------------------------------------------------------------------


def pinned(**config):
    """Robot 0 against the wall with robot 1 leaning on it."""
    poses = [(8.0, HALF + 0.005, 0.0), (8.0, 3 * HALF + 0.01, 0.0)]
    return stage(poses, replace(NOMINAL, **config) if config else NOMINAL)


def test_a_pin_is_called_after_three_seconds_and_again_every_three():
    env, w = pinned()
    penalty = env.config.reward.foul
    lost = 0
    for t in range(1, 101):
        _, reward, *_ = env.step(_lean())
        if w["fouls"][1] == 1 and not lost:
            lost = t
            assert reward[0, 1] < penalty + 1.0
        assert w["outcome"] == Outcome.RUNNING
    assert lost * 0.08 == pytest.approx(3.0, abs=0.25)
    assert w["fouls"][1] == 2
    assert w["fouls"][0] == 0
    assert w["pinned_s"][0] > 7.5


def _lean():
    a = STILL.copy()
    a[0, 1] = (0, -0.5, 0)
    return a


def test_one_robot_in_the_way_is_not_a_pin():
    env, w = stage([(6.5, 1.5, 0.0), (6.5 + 2 * HALF + 0.005, 1.5, 0.0)])
    drive(env, 60, r0=(1, 0, 0), r1=(-1, 0, 0))
    assert w["contact_s"][0] > 4.0
    assert w["pin"].max() == 0.0


def test_the_pin_count_survives_a_short_retreat_and_ends_after_a_long_one():
    env, w = pinned()
    for _ in range(25):
        env.step(_lean())
    assert w["pin"][1, 0] == pytest.approx(2.0, abs=0.1)
    drive(env, 12, r1=(0, 1, 0))
    assert math.hypot(w["x"][1] - 8.0, w["y"][1] - 1.376) > env.config.pin_distance
    held = w["pin"][1, 0]
    assert 2.0 < held < 3.0
    drive(env, 12)
    assert w["pin"][1, 0] == held
    drive(env, 30)
    assert w["pin"][1, 0] == 0.0
    assert w["fouls"].sum() == 0


def camped(config=NOMINAL, others=1):
    """A driver 1.5 m short of its target, and defenders on or beside the target."""
    poses = [(13.5, 1.2, 0.0), (15.0, 1.2, 0.0), (15.0, 2.5, 0.0)][: others + 1]
    env, w = stage(poses, config, Lineup.DUEL)
    w["role"][1:], w["team"][1:], w["behaviour"][1:], w["mark"][1:] = 1, 1, 0, 0
    for k in ("plant", "mass", "moi", "half", "max_speed", "delay"):
        w[k][2] = w[k][1]
    return env, w


def test_camping_on_the_target_draws_fouls_and_leaving_ends_the_count():
    env, w = camped()
    total, (obs, *_) = drive(env, 36)
    assert w["fouls"][1] == 0
    mine, against = ak.OBS_TRACKS + 18, ak.OBS_TRACKS + 17
    assert obs[0, 1, mine] == obs[0, 0, against] == pytest.approx(36 * 0.08 / 3)
    drive(env, 4)
    assert w["fouls"][1] == 1 and w["fouls"][0] == 0
    total, _ = drive(env, 36)
    assert w["fouls"][1] == 2 and total[1] < env.config.reward.foul + 3.0

    env, w = camped()
    drive(env, 30)
    w["x"][1] = 11.0
    drive(env, 30)
    assert w["camp"][0] == pytest.approx(2.4)
    drive(env, 10)
    assert w["camp"][0] == 0.0 and w["fouls"].sum() == 0


def test_camping_counts_only_while_the_driver_is_near_and_not_per_defender():
    env, w = camped()
    w["x"][0] = 9.0
    drive(env, 60)
    assert w["camp"][0] == 0.0

    env, w = camped(others=2)
    for k in range(40):
        w["x"][1:3] = (15.0, 11.0) if k // 10 % 2 else (11.0, 15.0)
        w["vx"][:] = w["vy"][:] = 0.0
        env.step(STILL)
    assert w["fouls"][1:3].sum() == 1


def test_lawful_scripts_leave_the_target_before_a_foul():
    def camped_out(lawful):
        n = 200
        c = replace(ArenaConfig(), lawful=lawful, defender_weights=(0, 1, 0, 0))
        env = ArenaEnv(n, c, autoreset=False)
        env.reset(0, lineups=Lineup.DEFENDED)
        s = env.state
        s["x"][:, 0] = s["tx"][:, 0] + np.where(s["tx"][:, 0] > 8, -1.8, 1.8)
        s["y"][:, 0] = s["ty"][:, 0]
        fouled = np.zeros(n, bool)
        for _ in range(120):
            env.step(np.zeros((n, MAX_ROBOTS, 3)))
            fouled |= s["cfouls"][:, 0] > 0
        return fouled.mean()

    stubborn = camped_out(0.0)
    assert stubborn > 0.3
    assert camped_out(1.0) < 0.2 * stubborn


def test_rewards_keep_their_order():
    c, r = ArenaConfig(), ArenaReward()
    steps = c.timeout_s / c.decision_dt
    assert r.time * steps + r.timeout > r.crash
    assert -r.foul > r.defend_time * c.pin_limit_s / c.decision_dt
    whole_episode = r.defend_time * steps + r.defend_hold - r.defend_arrive
    assert -r.foul * math.floor(c.timeout_s / c.pin_limit_s - 1e-9) > whole_episode
    assert r.heading_progress * math.pi < r.progress * r.heading_fade


# --- roles ----------------------------------------------------------------------------


def test_a_defender_earns_what_its_mark_loses():
    """Standing in the way beats standing aside, and letting the mark arrive costs."""
    env, w = stage([(6.5, 1.2, 0.0), (6.55 + 2 * HALF, 1.2, 0.0)])
    blocking, _ = drive(env, 25, r0=(1, 0, 0), r1=(-1, 0, 0))
    env, w = stage([(6.5, 1.2, 0.0), (8.2, 6.5, 0.0)])
    aside, _ = drive(env, 25, r0=(1, 0, 0))
    assert blocking[1] > aside[1] + 3.0

    env, w = stage([(14.95, 1.2, 0.0), (8.0, 5.0, 0.0)])
    total, (_, _, terminated, truncated, _) = drive(env, 1)
    assert w["outcome"] == Outcome.ARRIVED
    assert total[0] > 9.0 and total[1] < -9.0
    assert terminated[0, :2].all() and not truncated.any()


def test_scripted_defenders_delay_a_driver():
    """Same seeds, same driver: more robots in the way must mean fewer arrivals."""

    def arrivals(lineup, **config):
        n = 150
        env = ArenaEnv(n, replace(ArenaConfig(), **config), split="validation")
        obs = env.reset(seeds=seeds_for("validation", Scenario.EMPTY, n), lineups=lineup)
        driver = Baseline(env.spec)
        a = np.zeros((n, MAX_ROBOTS, 3), np.float32)
        while (env.state["outcome"] == 0).any():
            a[:, 0] = driver.act(obs[:, 0], env.state["outcome"] == 0)
            obs, *_ = env.step(a)
        return (env.state["outcome"] == Outcome.ARRIVED).mean()

    free = arrivals(Lineup.EMPTY)
    walled = arrivals(Lineup.DEFENDED, defender_weights=(0, 1, 0, 0))
    assert free > 0.85
    assert walled < free - 0.1


def test_other_drivers_get_new_targets_and_are_truncated_with_the_world():
    env = ArenaEnv(400, autoreset=False)
    env.reset(0, lineups=Lineup.MATCH)
    s = env.state
    brains = s["behaviour"] == Behaviour.BRAIN
    second = np.argwhere((brains & (s["role"] == Role.DRIVER))[:, 1:])
    assert len(second) > 100
    q, i = second[0] + [0, 1]
    s["x"][q, i], s["y"][q, i], s["yaw"][q, i] = s["tx"][q, i], s["ty"][q, i], s["tyaw"][q, i]
    for j in range(MAX_ROBOTS):
        if j != i:
            s["x"][q, j] = (s["x"][q, i] + 6.0 + 1.2 * j) % 15.0
    target = s["tx"][q, i]
    _, reward, terminated, truncated, _ = env.step(np.zeros((400, MAX_ROBOTS, 3)))
    assert terminated[q, i] and reward[q, i] > 8.0 and s["arrivals"][q, i] == 1
    assert s["tx"][q, i] != target and s["t0"][q, i] == s["tick"][q]
    assert not terminated[q, 0] and s["outcome"][q] == 0

    s["tick"][:] = env._k.timeout_ticks - 1
    s["t0"][:, 0] = 0
    s["t0"][:, 1:] = s["tick"][0] - 100
    _, _, terminated, truncated, info = env.step(np.zeros((400, MAX_ROBOTS, 3)))
    ended = info["done"]
    assert ended.mean() > 0.99
    other = brains & (s["role"] == Role.DRIVER) & ended[:, None] & (s["verdict"] == 0)
    other[:, 0] = False
    assert truncated[other].all()
    on_primary = brains & (s["role"] == Role.DEFENDER) & (s["mark"] == 0) & ended[:, None]
    assert terminated[on_primary].all() and not truncated[on_primary].any()


def test_a_new_target_does_not_wipe_a_moving_drivers_memory():
    """Its last commands are still on their way, so it has to go on seeing them."""
    env = ArenaEnv(200, autoreset=False)
    env.reset(0, lineups=Lineup.MATCH)
    s = env.state
    driver = (s["behaviour"] == Behaviour.BRAIN) & (s["role"] == Role.DRIVER)
    q, i = np.argwhere(driver[:, 1:])[0] + [0, 1]
    a = np.full((200, MAX_ROBOTS, 3), 0.3, np.float32)
    for _ in range(5):
        env.step(a)
    s["t0"][q, i] = -10_000
    _, _, terminated, *_ = env.step(a)
    assert terminated[q, i] and s["t0"][q, i] == s["tick"][q]
    np.testing.assert_allclose(s["prev"][q, i], 0.3, rtol=1e-6)
    assert np.abs(s["past"][q, i, :, 3:]).min() > 0.2


def test_wanderers_do_not_circle_their_goals():
    env = ArenaEnv(200, autoreset=False)
    env.reset(0, lineups=Lineup.WANDER)
    s = env.state
    here = np.arange(MAX_ROBOTS) < s["n"][:, None]
    here[:, 0] = False
    goal, since = s["tx"].copy(), np.zeros((200, MAX_ROBOTS))
    worst = 0
    for _ in range(150):
        env.step(np.zeros((200, MAX_ROBOTS, 3)))
        near = np.hypot(s["x"] - s["tx"], s["y"] - s["ty"]) < 1.5
        moving = np.hypot(s["vx"], s["vy"]) > 0.5
        since = np.where(here & near & moving & (goal == s["tx"]), since + 1, 0)
        goal = s["tx"].copy()
        worst = max(worst, (since >= 40).sum() / here.sum())
    assert worst < 0.01


# --- delay ----------------------------------------------------------------------------


def first_motion(delay, jitter, seed=0):
    rand = replace(
        ArenaRandomization.nominal(), command_delay=(delay,) * 2, command_jitter=(jitter,) * 2
    )
    env = ArenaEnv(64, replace(NOMINAL, randomization=rand), autoreset=False)
    env.reset(seed, lineups=Lineup.EMPTY)
    s = env.state
    moved = np.full(64, np.nan)
    a = np.zeros((64, MAX_ROBOTS, 3))
    a[:, 0, 0] = 1.0
    K = env._k._replace(decision_ticks=1)
    for t in range(2 * CMD_QUEUE):
        # One command, then one tick at a time.
        if t == 0:
            env._k = K
        ak.step_batch(
            s, env.field.arrays, env._k, a.astype(np.float32), env._obs, env._reward,
            env._terminated, env._truncated,
        )  # fmt: skip
        fresh = np.isnan(moved) & (np.hypot(s["vx"][:, 0], s["vy"][:, 0]) > 1e-9)
        moved[fresh] = t
    return moved


def test_commands_arrive_after_the_drawn_delay():
    assert (first_motion(3, 0) == 3).all()
    assert (first_motion(6, 0) == 6).all()
    late = first_motion(3, 3)
    assert late.min() == 3 and late.max() <= 6 and len(np.unique(late)) > 1


def test_every_accepted_delay_holds_with_a_command_every_tick():
    longest = CMD_QUEUE - 2
    for delay in range(longest + 1):
        assert (first_motion(delay, 0) == delay).all()
    late = first_motion(10, longest - 10)
    assert late.min() >= 10 and late.max() <= longest


@pytest.mark.parametrize("delay, jitter", [(CMD_QUEUE - 1, 0), (CMD_QUEUE, 0), (10, CMD_QUEUE)])
def test_a_delay_without_slack_for_a_command_every_tick_is_refused(delay, jitter):
    with pytest.raises(ValueError, match="delay plus jitter"):
        late = first_motion(delay, jitter)
        assert late.min() >= delay, f"obeyed after {late.min():.0f} ticks, not {delay}"


def test_200_ms_is_200_ms():
    rand = replace(ArenaRandomization.nominal(), command_delay=(10, 10))
    env = ArenaEnv(1, replace(NOMINAL, randomization=rand), autoreset=False)
    env.reset(0, lineups=Lineup.EMPTY)
    a = STILL.copy()
    a[0, 0, 0] = 1.0
    speeds = []
    for _ in range(3):
        env.step(a)
        speeds.append(float(np.hypot(env.state["vx"][0, 0], env.state["vy"][0, 0])))
    assert speeds[:2] == [0.0, 0.0] and speeds[2] > 0.0


def test_delay_reaches_200_ms_and_every_robot_draws_its_own():
    env = ArenaEnv(2000)
    env.reset(0, lineups=Lineup.MATCH)
    s = env.state
    here = np.arange(MAX_ROBOTS) < s["n"][:, None]
    delay = s["delay"][here]
    assert (delay.min(), delay.max()) == (1, 10)
    assert s["jitter"][here].max() == 3
    assert (s["delay"][:, 0] != s["delay"][:, 1]).mean() > 0.8


# --- observation ----------------------------------------------------------------------


def test_observation_starts_with_version_1s():
    """The same situation seen through both environments."""
    env = DriveEnv(64, autoreset=False)
    old = env.reset(0, scenarios=Scenario.MIXED)
    see = LegacyObserver(env)
    for _ in range(10):
        np.testing.assert_allclose(see()[:, :OBS_SIZE], old, atol=1e-6)
        old, *_ = env.step(np.full((64, 3), 0.2))
    new = see()
    # Both hints point at the waypoint the simulator's own routing found.
    s = env.state
    d = np.hypot(s["wx"] - s["x"], s["wy"] - s["y"])
    far = d > 0.1
    np.testing.assert_allclose(new[far, ak.OBS_HINT], ((s["wx"] - s["x"]) / d)[far], atol=1e-5)
    assert np.isfinite(new).all()


def test_tracks_outlive_a_dropout_and_beat_raw_sightings():
    rand = replace(
        ArenaRandomization.nominal(), other_pos_sigma=(0.1, 0.1), other_vel_sigma=(0.3, 0.3)
    )
    env = ArenaEnv(400, replace(NOMINAL, randomization=rand), autoreset=False)
    env.reset(0, lineups=Lineup.WANDER)
    s = env.state
    for _ in range(25):
        env.step(np.zeros((400, MAX_ROBOTS, 3)))
    j = np.arange(MAX_ROBOTS)[None] < s["n"][:, None]
    j[:, 0] = False
    track = np.hypot(s["track"][:, 0, :, 0] - s["x"], s["track"][:, 0, :, 1] - s["y"])[j]
    raw = np.hypot(s["sx"][:, 0] - s["x"], s["sy"][:, 0] - s["y"])[j]
    assert np.sqrt((track**2).mean()) < 0.8 * np.sqrt((raw**2).mean())

    s["sdrop"][:, 0] = 0.4
    frozen = s["sx"][:, 0].copy()
    for _ in range(4):
        env.step(np.zeros((400, MAX_ROBOTS, 3)))
    live = j & (s["outcome"] == 0)[:, None] & (np.hypot(s["vx"], s["vy"]) > 0.8)
    assert live.sum() > 50
    np.testing.assert_array_equal(s["sx"][:, 0][live], frozen[live])
    track = np.hypot(s["track"][:, 0, :, 0] - s["x"], s["track"][:, 0, :, 1] - s["y"])[live]
    stale = np.hypot(s["sx"][:, 0] - s["x"], s["sy"][:, 0] - s["y"])[live]
    assert np.median(track) < 0.5 * np.median(stale)


def test_detour_is_the_shortest_route_the_baseline_finds():
    env = ArenaEnv(300, NOMINAL, autoreset=False)
    env.reset(0, lineups=Lineup.PARKED)
    F, s = env.field.arrays, env.state
    checked = 0
    for e in s:
        n = int(e["n"])
        slow = np.ones(n, np.int64)
        slow[0] = 0
        x, y, gx, gy = (float(e[k][0]) for k in ("x", "y", "tx", "ty"))
        ox, oy = e["x"][:n].copy(), e["y"][:n].copy()
        G, table = _route_around(F, gx, gy, ox, oy, slow, 1.1)
        want, wx, wy = route(G, table, x, y, gx, gy)
        got, ax, ay = ak.route_between(F, x, y, gx, gy, ox, oy, 1.1 * slow)
        if want < 1e8 and got < 1e8:
            assert got == pytest.approx(want, abs=0.12)
            checked += 1
        else:
            assert (want < 1e8) == (got < 1e8)
    assert checked > 200


def test_a_parked_robot_on_the_route_bends_the_hint():
    env, w = stage([(6.5, 1.2, 0.0), (8.5, 1.3, 0.0)])
    _, (obs, *_) = drive(env, 8)
    o = obs[0, 0]
    assert o[ak.OBS_DETOUR] == 1.0
    assert o[ak.OBS_HINT + 1] == pytest.approx(0.0, abs=0.05)
    assert abs(o[ak.OBS_DETOUR + 2]) > 0.3
    assert o[ak.OBS_DETOUR + 4] > 0.0


class HintFollower:
    """Drives slowly along one of the two route hints and ignores everything else."""

    def __init__(self, hint):
        self.hint, self.flips, self.steps, self.last = hint, 0, 0, None

    def act(self, obs, active):
        d, left = obs[:, self.hint : self.hint + 2], obs[:, ak.OBS_HINT + 3] * 10
        if self.last is not None:
            far = active & (left > 1.0)
            self.flips += ((d * self.last).sum(1)[far] < 0.5).sum()
            self.steps += far.sum()
        self.last = d.copy()
        v = np.minimum(left * 1.3 / (4 * obs[:, OBS_LIMITS]), 0.35)
        yaw = np.arctan2(obs[:, OBS_TARGET_YAW + 1], obs[:, OBS_TARGET_YAW])
        return np.column_stack((d * v[:, None], np.clip(0.25 * yaw, -1, 1)))


def test_following_the_detour_hint_gets_around_parked_robots():
    seeds = np.arange(8_000_000, 8_000_300, dtype=np.uint64)

    def follow(hint):
        follower = HintFollower(hint)
        e = run_worlds(lambda _: follower, Lineup.PARKED, seeds, split="train")
        return summarize(e), follower

    plain, _ = follow(ak.OBS_HINT)
    bent, follower = follow(ak.OBS_DETOUR + 1)
    assert bent["touched_robot"] < 0.6 * plain["touched_robot"]
    assert bent["arrived"] > plain["arrived"] + 0.04
    # It once jumped between ways around on one decision in nine.
    assert follower.flips < 0.04 * follower.steps


def test_version_1s_world_judges_arena_controllers_as_it_always_did():
    """Whatever reads only version 1's part of the observation must get version 1's result."""
    seeds = seeds_for("validation", Scenario.MIXED, 40)
    want = run_episodes(Baseline, Scenario.MIXED, seeds)
    got = run_legacy("baseline_v1", Scenario.MIXED, seeds)
    assert got.tobytes() == want.tobytes()


def test_the_retuned_baseline_copes_with_contact_and_delay():
    def arrived(who, lineup):
        seeds = np.arange(9_000_000, 9_000_120, dtype=np.uint64)
        return summarize(run_worlds(who, lineup, seeds, split="train"))["arrived"]

    assert arrived("baseline", Lineup.EMPTY) > 0.9
    assert arrived("baseline", Lineup.DEFENDED) > arrived("baseline_v1", Lineup.DEFENDED) + 0.08


def test_evaluation_fills_every_slot_that_needs_a_brain():
    seeds = seeds_for("validation", Lineup.MATCH, 20)
    with pytest.raises(ValueError, match="needs opponents"):
        run_worlds("baseline", Lineup.MATCH, seeds)
    e = run_worlds("baseline", Lineup.MATCH, seeds, opponents=("path_follower", "baseline_v1"))
    assert (e["outcome"] != Outcome.RUNNING).all()
    others = e["behaviour"][:, 1:] == Behaviour.BRAIN
    assert set(e["brain"][:, 1:][others]) == {1, 2}
    assert (e["brain"][:, 0] == 0).all()
    assert (e["travel"][:, 1:][others & (np.arange(1, 6) < e["n"][:, None])] > 0).mean() > 0.9


def test_defenders_are_not_told_the_targets_unless_configured():
    for share in (0.0, 1.0):
        env = ArenaEnv(64, replace(NOMINAL, defender_knows_goal=share), autoreset=False)
        obs = env.reset(0, lineups=Lineup.DUEL)
        s = env.state
        np.testing.assert_allclose(
            obs[:, 1, OBS_TARGET] * 5, s["x"][:, 0] - s["x"][:, 1], atol=1e-4
        )
        assert (obs[:, 1, ak.OBS_GOAL] == share).all()
        assert (obs[:, 1, ak.OBS_GOAL + 1 : ak.OBS_GOAL + 3].any(1) == bool(share)).all()
        before = obs.copy()
        s["tx"][:, 0] += 0.5
        ak.privileged_batch(s, env.field.arrays, env._k, env._priv)
        after = np.zeros_like(before[0, 0])
        for q in range(8):
            ak.write_agent(s[q], env.field.arrays, env._k, 1, after)
            assert np.array_equal(after, before[q, 1]) == (share == 0.0)


def test_observations_do_not_depend_on_what_the_robot_cannot_know():
    """Change every state field of the other robots in turn. Team colours and the referee's
    counts are public; a defender also shares its mark's clock."""
    env = ArenaEnv(40, autoreset=False)
    env.reset(1, lineups=Lineup.MATCH)
    for _ in range(15):
        env.step(np.full((40, MAX_ROBOTS, 3), 0.2))
    s, F = env.state, env.field.arrays
    seen = set()
    per_robot = [k for k in s.dtype.names if s.dtype[k].shape[:1] == (MAX_ROBOTS,)]
    before, after = np.zeros((2, ak.ARENA_OBS_SIZE), np.float32)
    for q, i in np.argwhere((s["behaviour"] == 0) & (np.arange(MAX_ROBOTS) < s["n"][:, None])):
        ak.write_agent(s[q], F, env._k, i, before)
        for k in per_robot:
            old = s[k][q].copy()
            others = np.arange(MAX_ROBOTS) != i
            s[k][q][others] += 1
            ak.write_agent(s[q], F, env._k, i, after)
            s[k][q] = old
            if not np.array_equal(before, after):
                seen.add((k, int(s["role"][q, i])))
    assert {k for k, _ in seen} <= {"team", "role", "pin", "camp", "t0"}
    assert ("t0", Role.DRIVER) not in seen


# --- opponents ------------------------------------------------------------------------


class Constant:
    def __init__(self, value):
        self.value, self.seen = value, 0

    def act(self, obs, active):
        self.seen += int(active.sum())
        return np.full((len(obs), 3), self.value, np.float32)


def test_pool_members_drive_the_robots_drawn_for_them():
    env = ArenaEnv(600)
    env.set_brains(driver=(0.5, 0.0, 0.5), defender=(0.2, 0.4, 0.4))
    obs = env.reset(0, lineups=Lineup.MATCH)
    share = [(env.brain[env.role == Role.DEFENDER] == k).sum() for k in range(3)]
    assert share[1] + share[2] > 2.5 * share[0] > 0
    assert (env.brain[:, 0] == 0).all()
    assert not (env.brain[:, 1:][env.role[:, 1:] == Role.DRIVER] == 1).any()
    members = [Constant(0.1), Constant(0.2)]
    pool = OpponentPool(env.spec, [lambda _: members[0], lambda _: members[1]])
    a = pool.act(obs, env.brain, np.full((600, MAX_ROBOTS, 3), -1.0, np.float32))
    for k, value in ((0, -1.0), (1, 0.1), (2, 0.2), (-1, -1.0)):
        assert (a[env.brain == k] == np.float32(value)).all()
    with pytest.raises(ValueError, match="pool members"):
        OpponentPool(env.spec, []).act(obs, env.brain, a)


def test_version_1_controllers_drive_in_the_arena():
    """The baseline reads nothing beyond version 1's part of the observation."""
    env = ArenaEnv(20, autoreset=False)
    obs = env.reset(0, lineups=Lineup.EMPTY)
    a = Baseline(env.spec).act(obs[:, 0])
    b = Baseline(env.spec).act(np.ascontiguousarray(obs[:, 0, :OBS_SIZE]))
    np.testing.assert_array_equal(a, b)
    assert OBS_SIZE == OBS_OTHERS + 30


# --- seeds and held-out ---------------------------------------------------------------


def test_training_and_validation_cannot_meet_held_out_behaviours():
    unseen = tuple(1.0 if k == Lineup.UNSEEN else 0.0 for k in Lineup)
    for split in ("train", "validation"):
        with pytest.raises(ValueError, match="GOALKEEPER"):
            ArenaEnv(4, replace(ArenaConfig(), lineup_weights=unseen), split=split)
    with pytest.raises(ValueError, match="held-out"):
        ArenaEnv(4).reset(0, lineups=Lineup.UNSEEN)
    with pytest.raises(ValueError, match="held_out_v2"):
        ArenaEnv(4, split="held_out")
    env = ArenaEnv(4000)
    env.reset(0)
    assert not np.isin(env.state["behaviour"], [int(b) for b in HELD_OUT_BEHAVIOURS]).any()
    assert set(np.unique(env.state["lineup"])) == set(range(len(Lineup) - 1))


def test_opening_the_held_out_seeds_is_logged(tmp_path, monkeypatch):
    """With stand-in seeds, so the test itself does not open them."""
    monkeypatch.setitem(SEED_RANGES, "held_out_v2", SEED_RANGES["sandbox"])
    monkeypatch.setattr(config, "LEDGER", tmp_path / "log.jsonl")
    seeds = seeds_for("sandbox", Scenario.EMPTY, 3)
    for uses, make in enumerate((ArenaEnv, DriveEnv), start=1):
        make(3, split="held_out_v2").reset(seeds=seeds)
        assert len(config.LEDGER.read_text().splitlines()) == uses


@pytest.mark.parametrize("kind", HELD_OUT_BEHAVIOURS)
def test_held_out_behaviours_do_what_they_say(kind):
    """On sandbox seeds, against a primary that stands still or drives straight."""
    n = 60
    env = ArenaEnv(n, split="sandbox")
    env.reset(seeds=seeds_for("sandbox", Scenario.EMPTY, n), lineups=Lineup.UNSEEN)
    s = env.state
    mine = (s["behaviour"][:, 1] == kind).nonzero()[0]
    assert len(mine) > 10
    near, touched = [], np.zeros(n)
    for _ in range(90):
        was = s["touch"][:, 0, 1] < 0.1
        env.step(np.zeros((n, MAX_ROBOTS, 3)))
        touched += (s["touch"][:, 0, 1] < 0.1) & ~was
        near.append(np.hypot(s["x"][:, 1] - s["tx"][:, 0], s["y"][:, 1] - s["ty"][:, 0]))
    if kind == Behaviour.GOALKEEPER:
        assert np.median(near[-1][mine]) < 2.0
    elif kind == Behaviour.HIT_AND_RUN:
        assert np.median(touched[mine]) >= 2
    else:
        assert np.median(np.ptp(np.array(near)[40:, mine], axis=0)) > 0.4


def test_a_world_depends_only_on_its_seed_and_actions():
    seeds = np.arange(100, 164, dtype=np.uint64)

    def run(order, threads):
        env = ArenaEnv(len(order), autoreset=False, threads=threads)
        env.reset(seeds=seeds[order])
        for k in range(25):
            env.step(np.full((len(order), MAX_ROBOTS, 3), 0.3 * math.sin(k), np.float32))
        return env.state.copy(), env._obs.copy()

    full, obs = run(np.arange(64), 4)
    assert run(np.arange(64), 1)[0].tobytes() == full.tobytes()
    one, seen = run(np.array([7]), 1)
    assert one[0].tobytes() == full[7].tobytes()
    np.testing.assert_array_equal(seen[0], obs[7])


def test_autoreset_hands_over_the_last_observation_and_fresh_seeds():
    env = ArenaEnv(64)
    env.reset(0)
    rng = np.random.default_rng(0)
    seeds = [env.state["seed"].copy()]
    for _ in range(200):
        obs, _, terminated, truncated, info = env.step(rng.uniform(-1, 1, (64, MAX_ROBOTS, 3)))
        done = info["done"]
        assert len(info["episodes"]) == done.sum()
        assert (info["episodes"]["outcome"] > 0).all()
        if done.any():
            assert (obs[done, 0, OBS_TIME] == 1.0).all()
            assert (info["final_obs"][done, 0, OBS_TIME] < 1.0).all()
            assert terminated[done, 0].all()
            old = info["final_privileged"][done]
            assert old.shape[1:] == (MAX_ROBOTS, ak.PRIV_SIZE) and old[:, 0].any(-1).all()
            assert not np.array_equal(old, env.privileged()[done])
            seeds.append(env.state["seed"][done].copy())
    seeds = np.concatenate(seeds)
    assert len(seeds) > 120 and len(np.unique(seeds)) == len(seeds)
    assert seeds.max() < SEED_RANGES["train"][1]
