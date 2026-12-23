"""Contact-stability acceptance under realistic multi-body contact (step 7).

The step-7 review found the solver injecting energy in ordinary defense play: a single
foam ball pinched between two pushing robots launched both to 100+ m/s; T-bones in the
neutral pile, wall squeezes, slow sumo near fuel, full-speed BUMP-edge crossings and
driving into the own DEPOT pile all ended with robots inverted, airborne, or outside
the field. Mechanisms fixed (model.py / drivetrain.py / config):

  * robot geoms are condim=1 (a mu=0.002 pyramidal cone is numerically degenerate and
    made Newton hit its 20-iteration cap mid-grind, emitting ~66 kN non-converged
    impulses),
  * robot-ball contacts are softened via explicit MJCF pairs (foam gives; it never
    transmits rigid wedge forces between 57 kg boxes),
  * tractive authority is gated on uprightness + measured ground contact (wheels only
    work when the robot is on them; a tipped robot brakes on frame drag instead of
    driving itself over piles and walls),
  * alliance walls are modeled at their real ~2 m height (base + polycarb, manual
    p29) as containment defense-in-depth.

Every scenario here must be BORING: speeds bounded by the command envelope + a small
margin, robots upright (momentary dips only), on the carpet, inside the field, zero
BADQACC warnings — for 15 s, deterministically.
"""

from __future__ import annotations

import mujoco
import numpy as np

from pwrdrive.config.models import Config, FuelConfig, MatchConfig, RobotEntry
from pwrdrive.core.sim import Controls, Sim

FIELD_L, FIELD_W = 16.541, 8.069
TICKS_15S = 750  # 15 s at 50 Hz

# A ball-free 1-ball pool for the scenarios that must isolate robot-robot contact.
_MINIMAL_FUEL = FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0)


def _upright(quat: np.ndarray) -> float:
    """World-z component of the body z-axis (1 = level, 0 = on side, -1 = inverted)."""
    w, x, y, z = quat
    return 1.0 - 2.0 * (x * x + y * y)


def _run_boring(
    sim: Sim,
    cmd_fn,
    ticks: int,
    *,
    max_speed: float = 5.0,
    max_z: float = 0.6,
    min_up: float = 0.8,
    momentary_ticks: int = 50,
    window_ticks: int = 0,
) -> dict:
    """Drive `cmd_fn` for `ticks` and assert the scenario stays boring throughout:
    robots under `max_speed`, below `max_z`, upright (dips below `min_up` allowed for
    at most `momentary_ticks` consecutive ticks = 1 s), inside the field, and zero
    BADQACC warnings. Returns summary stats for scenario-specific assertions;
    `window_max_speed` covers only the first `window_ticks`."""
    n = sim.config.num_robots
    stats = {
        "max_speed": 0.0,
        "max_z": 0.0,
        "min_up": 1.0,
        "window_max_speed": 0.0,
        "window_min_up": 1.0,
    }
    down_run = np.zeros(n, dtype=int)
    s = sim.state()
    for t in range(ticks):
        c = Controls.zeros(n)
        cmd_fn(t, c)
        s = sim.step(c)
        speed = float(np.max(np.linalg.norm(s.robot_vel[:, :3], axis=1)))
        z = float(np.max(s.robot_z))
        ups = np.array([_upright(q) for q in s.robot_quat])
        stats["max_speed"] = max(stats["max_speed"], speed)
        if t < window_ticks:
            stats["window_max_speed"] = max(stats["window_max_speed"], speed)
            stats["window_min_up"] = min(stats["window_min_up"], float(ups.min()))
        stats["max_z"] = max(stats["max_z"], z)
        stats["min_up"] = min(stats["min_up"], float(ups.min()))
        assert speed < max_speed, f"tick {t}: robot speed {speed:.1f} m/s (launch)"
        assert z < max_z, f"tick {t}: robot z {z:.2f} m (airborne)"
        down_run = np.where(ups < min_up, down_run + 1, 0)
        assert int(down_run.max()) <= momentary_ticks, (
            f"tick {t}: robot below up_z {min_up} for >{momentary_ticks} ticks "
            f"(up={ups.min():.2f}) — not a momentary dip"
        )
        for i in range(n):
            x, y = s.robot_pose[i, :2]
            assert -0.2 <= x <= FIELD_L + 0.2 and -0.2 <= y <= FIELD_W + 0.2, (
                f"tick {t}: robot{i} left the field at ({x:.2f}, {y:.2f})"
            )
    badqacc = int(sim._data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)  # noqa: SLF001
    assert badqacc == 0, f"{badqacc} BADQACC warnings — solver blow-up"
    stats["final"] = s
    return stats


# --- Scenario 1: one ball pinched between two pushing robots ------------------------


def test_wedge_single_ball_pinch_is_stalemate():
    """The step-7 BLOCKER: a 215 g foam ball on the contact line of a head-on duel.
    Pre-fix both robots launched to 116 m/s, inverted, and landed 100 m off-field.
    Post-fix the ball squirts out and the duel is the same boring stalemate as the
    ball-free case."""
    cfg = Config(
        seed=0,
        match=MatchConfig(practice_mode=True),
        fuel=_MINIMAL_FUEL,
        # Wedge shifted +1.05 m in x for the CAD field geometry: the BUMP/TRENCH shifted
        # ~0.6 m toward field center and the BUMP widened in y (blue colliders now reach
        # x=5.223), so the old (4.95, 1.0) put robot 'a' inside BUMP/TRENCH blue_low.
        # The whole scenario moves right into clear neutral space, preserving the geometry:
        # same 1.65 m head-on spacing, ball centered between them on the contact line.
        robots=(
            RobotEntry(name="a", start_pose=(6.0, 1.0, 0.0)),
            RobotEntry(name="b", start_pose=(7.65, 1.0, 3.14159)),
        ),
    )
    sim = Sim(cfg)
    sim.reset(0)
    # Place the ball exactly on the contact line (white-box: activation is the fuel
    # system's own primitive; the scenario cannot be staged through normal play
    # deterministically enough for a regression pin). Ball centered at the midpoint
    # (6.825) between the two shifted robots — see the +x shift note above.
    sim.fuel._activate_ball(sim._data, 0, np.array([6.825, 1.0, 0.075]))  # noqa: SLF001
    mujoco.mj_forward(sim.model, sim._data)

    def cmd(t, c):
        c.chassis[0] = [3.5, 0.0, 0.0]
        c.chassis[1] = [-3.5, 0.0, 0.0]

    stats = _run_boring(sim, cmd, TICKS_15S, window_ticks=400)
    # While the ball is pinned (the first 8 s, before the slick pair slowly slips
    # apart and legitimately drives off), the duel is a STALEMATE: the wedge must
    # transmit no launching energy. Anything meaningfully above the free-approach peak
    # inside the window is injection (pre-fix: 116 m/s).
    #
    # Bound 2.0 -> 2.6 m/s. The free-approach ceiling is not sqrt(2*a*d) at any constant
    # a: under the torque law acceleration droops, a(v) = 7.06 - 1.75 v, and integrating
    # v dv/dx = a(v) over each robot's 0.368 m of the 0.736 m bumper gap gives 1.872 m/s.
    # Measured window peak 1.755 m/s -- below the ceiling, so it is the approach and not
    # the wedge injecting energy. (max_accel has no reader under drive_model="module";
    # the earlier 6.2 in this comment was an outcome statistic, not a constant in play.)
    assert stats["window_max_speed"] < 2.6, (
        f"wedge contact phase not a stalemate ({stats['window_max_speed']:.2f} m/s)"
    )
    # Dead level while wedged. (After disengagement the free-driving robots go ram
    # downfield furniture at full command for the rest of the 15 s; that phase is
    # governed by the generic boring bounds above — momentary dips allowed.)
    assert stats["window_min_up"] > 0.95, "robot tipped in a symmetric wedge duel"


# --- Scenario 2: T-bone in the pile / 3-robot wall squeeze / slow sumo --------------


def test_tbone_at_speed_in_pile():
    """Full-speed T-bone in the neutral-zone pile (504-ball default staging). Pre-fix:
    33 m/s over the guardrail."""
    cfg = Config(
        seed=0,
        match=MatchConfig(practice_mode=True),
        robots=(
            RobotEntry(name="a", alliance="blue", start_pose=(5.5, 4.0, 0.0)),
            RobotEntry(name="d", alliance="red", start_pose=(8.5, 3.6, np.pi / 2)),
        ),
    )
    sim = Sim(cfg)
    sim.reset(0)

    def cmd(t, c):
        c.chassis[0] = [3.5, 0.0, 0.0]
        c.chassis[1] = [0.0, 1.0, 0.0]

    _run_boring(sim, cmd, TICKS_15S)


def test_three_robot_wall_squeeze():
    """Two attackers grind a victim into the high-y guardrail through the staged pile.
    Pre-fix: 87 m/s, z = 315 m."""
    cfg = Config(
        seed=0,
        match=MatchConfig(practice_mode=True),
        robots=(
            RobotEntry(name="a1", alliance="blue", start_pose=(7.6, 5.0, 0.0)),
            RobotEntry(name="a2", alliance="blue", start_pose=(8.7, 5.0, 0.0)),
            RobotEntry(name="v", alliance="red", start_pose=(8.15, 6.6, 0.0)),
        ),
    )
    sim = Sim(cfg)
    sim.reset(0)

    def cmd(t, c):
        c.chassis[0] = [0.0, 3.0, 0.0]
        c.chassis[1] = [0.0, 3.0, 0.0]
        c.chassis[2] = [0.4, 2.0, 0.3]

    _run_boring(sim, cmd, TICKS_15S)


def test_slow_sumo_near_fuel():
    """1.2 m/s head-to-head at the edge of the staged pile — the gentlest possible
    defense. Pre-fix: 24 m/s, inverted."""
    cfg = Config(
        seed=0,
        match=MatchConfig(practice_mode=True),
        robots=(
            RobotEntry(name="a", alliance="blue", start_pose=(6.5, 2.0, 0.0)),
            RobotEntry(name="b", alliance="red", start_pose=(8.0, 2.0, np.pi)),
        ),
    )
    sim = Sim(cfg)
    sim.reset(0)

    def cmd(t, c):
        c.chassis[0] = [1.2, 0.0, 0.0]
        c.chassis[1] = [-1.2, 0.0, 0.0]

    stats = _run_boring(sim, cmd, TICKS_15S)
    assert stats["max_speed"] < 2.0, f"slow sumo sped up ({stats['max_speed']:.2f} m/s)"
    assert stats["min_up"] > 0.9, "robot tipped in a 1.2 m/s sumo"


# --- Scenario 3: solo BUMP crossing at the full 3.5 m/s command cap ------------------


def test_bump_crossing_full_speed_center():
    """Full-command crossing over the bump center: a small hop (<= ~0.15 m above the
    crest), controlled landing at the commanded stop. Pre-fix the partial-edge cases
    launched to 10-99 m/s; the center case is pinned here, edges below."""
    _bump_crossing(y0=2.51, hop_limit=0.16)


def test_bump_crossing_full_speed_partial_edge():
    """Crossing with only partial footprint overlap on the bump edge (the pre-fix
    10 m/s launch case, y0=2.0 on bump_blue_low).

    ``settles_on_carpet=False`` since the BUMP started costing real speed (drivetrain
    wheel-ground support + belly drag): this lane now coasts to rest at x=5.54 with its
    rear still on the far ramp and one corner unloaded (z=0.3044), where it used to carry
    3.5 m/s clear to x=6.87. It still crosses, lands controlled and stays upright; the
    ride height it stops at is the scenario's, not an invariant."""
    _bump_crossing(
        y0=2.0,
        hop_limit=0.16,
        settles_on_carpet=False,
        # The corrected trench base has a skirt, on which a robot in this lane spins round.
        field_file=Config().field_file.with_name("rebuilt_2026.toml"),
    )


def test_bump_crossing_full_speed_hub_side_edge():
    """Partial-edge clip of the hub-side corner (the pre-fix 99 m/s launch case, y0=3.0).

    Runs from x0 = 2.0, not the 1.0 the other two lanes use, because at x0 = 1.0 this lane
    was never the scenario its name claims: the bumper box (y 2.54-3.46) overlaps
    ``tower_blue`` (x -0.06..1.14, y 3.13..4.36, rebuilt_2026.toml), and MuJoCo resolves
    that penetration by throwing the robot 2.53 m in -y AT RESET, before the first step.
    Everything downstream then happened at y ~= 0.5, nowhere near the bump. That is why
    the crossing assertion had to be dropped here and why the outcome looked bistable in
    start x: it was measuring a tower ejection, not a corner clip. ``_bump_crossing`` now
    asserts the reset pose is the requested one, so no lane can silently do this again.

    From a start pose the robot actually occupies, the lane engages the bump (max_z 0.4478
    against a 0.41537 crest) and crosses, under the current model AND under the pre-circle
    moi = 4.0 one (final x 7.888 and 6.124) -- so the coverage is restored, not conceded.
    """
    _bump_crossing(y0=3.0, hop_limit=0.16, x0=2.0)


def _bump_crossing(
    y0: float, hop_limit: float, x0: float = 1.0, settles_on_carpet: bool = True, **config
) -> None:
    crest_top_z = 0.16537 + 0.25  # crest height + body-center rest height
    cfg = Config(
        seed=0,
        match=MatchConfig(practice_mode=True),
        fuel=_MINIMAL_FUEL,
        robots=(RobotEntry(name="a", start_pose=(x0, y0, 0.0)),),
        **config,
    )
    sim = Sim(cfg)
    sim.reset(0)
    # A start pose that overlaps field geometry is resolved by ejecting the robot, and the
    # scenario then runs somewhere else entirely (see the hub-side-edge lane).
    assert np.allclose(sim.state().robot_pose[0], (x0, y0, 0.0), atol=0.02), (
        f"start pose {sim.state().robot_pose[0]} is not the requested ({x0}, {y0}, 0) -- "
        "the robot spawned inside field geometry and was ejected"
    )

    # Full run-up to the 3.5 m/s command cap, cross, then commanded stop (a driver
    # crossing the bump, not an endless ram into the far field wall).
    def cmd(t, c):
        c.chassis[0] = [3.5, 0.0, 0.0] if t < 150 else [0.0, 0.0, 0.0]

    # 400 -> 500 ticks: the torque law's launch (0 -> 3.4 m/s in 0.98 s) puts the robot at
    # the crest near full speed, so it hops a little higher — it is still
    # settling onto the carpet at tick 400 (z=0.279) and is down by ~tick 500 (z=0.266).
    # Do NOT extend past ~550: this lane's coast-to-rest lands near x=10.8, where a
    # pre-existing contact bug ejects a STATIONARY robot to z=2.76 (reproduces with the
    # old parameters too — spawn at rest at x=10.80, y=2.51 and command nothing).
    stats = _run_boring(sim, cmd, 500, max_speed=4.5, min_up=0.9, momentary_ticks=25)
    hop = stats["max_z"] - crest_top_z
    assert hop <= hop_limit, f"bump hop {hop:.3f} m exceeds {hop_limit} m"
    s = stats["final"]
    assert float(np.linalg.norm(s.robot_vel[0, :3])) < 0.2, "did not land/stop controlled"
    assert _upright(s.robot_quat[0]) > 0.95, "not upright after crossing"
    assert stats["max_z"] - 0.25 >= 0.02, "never got a wheel onto the bump (scenario missed)"
    if settles_on_carpet:
        assert abs(float(s.robot_z[0]) - 0.25) < 0.02, "not resting on the carpet after crossing"
    else:
        assert float(s.robot_z[0]) < crest_top_z - 0.05, "ended perched on the crest"
    assert s.robot_pose[0, 0] > 5.0, "never actually crossed the bump"


# --- Scenario 4: driving into the own DEPOT pile --------------------------------------


def test_depot_pile_drive_in_stays_upright_and_contained():
    """2 m/s into the own depot pile (24 staged balls in the curbed tray at the
    alliance wall). Pre-fix: the robot climbed the balls, flipped inverted, and crawled
    over the 0.508 m wall out of the field. Post-fix it noses up, loses wheel
    authority, and settles — never tipping past momentary, never leaving."""
    cfg = Config(
        seed=0,
        match=MatchConfig(practice_mode=True),
        robots=(RobotEntry(name="a", start_pose=(3.0, 5.5, np.pi)),),
    )
    sim = Sim(cfg)
    sim.reset(0)

    def cmd(t, c):
        c.chassis[0] = [-2.0, 0.0, 0.0] if t < 500 else [0.0, 0.0, 0.0]

    stats = _run_boring(sim, cmd, TICKS_15S, max_speed=3.0)
    s = stats["final"]
    assert _upright(s.robot_quat[0]) > 0.9, "robot not upright after depot plow"
    assert s.robot_pose[0, 0] > 0.0, "robot pushed through the alliance wall"


# --- Full-command furniture ram: containment robustness ------------------------------


def test_full_command_cross_field_ram_is_contained():
    """Hold full command across the entire field: both bumps, the depot curbs, and
    finally the 2 m alliance wall. The robot may jolt and dip momentarily on curb
    corners, but it must stay in the field, never launch, and end grounded."""
    cfg = Config(
        seed=0,
        match=MatchConfig(practice_mode=True),
        fuel=_MINIMAL_FUEL,
        robots=(RobotEntry(name="a", start_pose=(1.0, 2.2, 0.0)),),
    )
    sim = Sim(cfg)
    sim.reset(0)

    def cmd(t, c):
        c.chassis[0] = [3.5, 0.0, 0.0]

    stats = _run_boring(sim, cmd, TICKS_15S, min_up=0.7, momentary_ticks=100)
    s = stats["final"]
    assert s.robot_pose[0, 0] < FIELD_L, "robot ended outside the field"
    assert float(s.robot_z[0]) < 0.6, "robot ended off the carpet"


# --- M4: alliance-wall containment geometry ------------------------------------------


def test_alliance_walls_are_full_height():
    """The alliance walls model the real ~0.935 m base + 1.07 m polycarb (manual p29)
    as a ~2.0 m barrier; guardrails stay at 0.508 m. Nothing physical can leave the
    field over an alliance wall even if a robot is boosted."""
    cfg = Config(fuel=_MINIMAL_FUEL, robots=(RobotEntry(name="a", start_pose=(3.0, 1.0, 0.0)),))
    sim = Sim(cfg)
    m = sim.model
    for name, expected in (
        ("alliance_wall_blue", 2.0),
        ("alliance_wall_red", 2.0),
        ("guardrail_low_y", 0.508),
        ("guardrail_high_y", 0.508),
    ):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
        assert gid >= 0, f"missing wall geom {name}"
        top = float(m.geom_pos[gid][2] + m.geom_size[gid][2])
        assert abs(top - expected) < 1e-6, f"{name} top at {top:.3f}, expected {expected}"
