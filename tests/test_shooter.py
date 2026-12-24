"""Tests for the flywheel + turret (core/shooter.py) and the shot outcome they gate.

Before this module existed a position-legal shot ALWAYS fired and ALWAYS scored: wheel
speed, aim and chassis motion appeared nowhere. These pin the three behaviours that fixes
that, against `docs/mechanism_parameters.md` §3-§4:

  * spin-up takes measured time, sags 12.7% per ball and recovers; a shot before spin-up
    does not feed at all;
  * the turret slews at a bounded rate with the measured 1.66 deg per rad/s tracking lag,
    so a chassis at its 7.6 rad/s ceiling out-runs it;
  * a shot's outcome depends on aim error, wheel-speed error and chassis yaw at release --
    firing while whipping the chassis is strictly worse than firing while still.
"""

from __future__ import annotations

import numpy as np

from pwrdrive.config.models import (
    Config,
    FuelConfig,
    MatchConfig,
    MechanismConfig,
    RobotEntry,
    ShooterConfig,
)
from pwrdrive.core.intake import FireRequest
from pwrdrive.core.match import TICK_DT
from pwrdrive.core.shooter import ShooterSystem
from pwrdrive.core.shooting import ShotResult
from pwrdrive.core.sim import Controls, Sim

# The blue robot's own hub sits at x ~ 4.6; this pose is in-zone, LOS-clear and ~2 m out.
IN_ZONE = (2.5, 4.0, 0.0)


def _cfg(shooter=None, start_pose=IN_ZONE, seed=0, preload=3):
    return Config(
        seed=seed,
        robots=(RobotEntry(name="b0", alliance="blue", control="idle", start_pose=start_pose),),
        fuel=FuelConfig(preload=preload),
        shooter=shooter or ShooterConfig(),
    )


def _fire(sim, robot=0, yaw_rate=0.0, tick=0):
    """Issue one FireRequest for the front path ball and return (result, event data)."""
    ball = int(sim._fuel.hoppers[robot][0])
    events = sim._shooting.tick(
        sim._data,
        tick,
        sim._robot_pose4(),
        [FireRequest(robot=robot, ball=ball)],
        np.zeros(sim._n, dtype=bool),
        sim._fsm,
        sim._rng_shooting,
        yaw_rate=np.full(sim._n, yaw_rate),
    )
    for e in events:
        if e.robot == robot and e.kind in {r.value for r in ShotResult}:
            return ShotResult(e.kind), e.data
    return ShotResult.NONE, ()


# --------------------------------------------------------------------------------------
# Flywheel
# --------------------------------------------------------------------------------------


def test_spin_up_takes_the_measured_time():
    """From rest to inside the 60 RPM band: not immediate, and inside the measured
    ramp + first-order envelope (5 813 RPM/s then tau = 0.099 s)."""
    c = ShooterConfig()
    sh = ShooterSystem(c, 1, TICK_DT)
    sh.spin_down()
    d, armed = np.array([3.0]), np.array([True])
    t_ready = None
    for k in range(100):
        sh.update(d, np.zeros(1), armed)
        if sh.spun_up()[0]:
            t_ready = (k + 1) * TICK_DT
            break
    assert t_ready is not None, "flywheel never reached the spun-up band"
    # 2333 RPM setpoint: 0.30 s of current-limited ramp then ~0.22 s of first-order tail.
    assert 0.35 < t_ready < 0.70, t_ready


def test_shot_before_spin_up_does_not_feed():
    """``start_ready=False`` starts the wheels at rest: the indexer refuses (HELD "spinup",
    exactly as ContinuousShooter gates it) until the flywheel comes up, then it fires."""
    sim = Sim(_cfg(shooter=ShooterConfig(start_ready=False)))
    sim.reset(0)
    sim.start_match()
    result, data = _fire(sim)
    assert result is ShotResult.HELD
    assert data == ("spinup",)
    for k in range(1, 60):
        result, _ = _fire(sim, tick=k)
        if result is ShotResult.FIRED:
            break
    assert result is ShotResult.FIRED, "flywheel never came up"
    assert k * TICK_DT > 0.3, "fired before a physically possible spin-up"


def test_ball_sags_the_wheels_and_they_recover():
    """A ball through the wheels costs the measured 12.7% (follower 18% deeper), which drops
    both out of the spun-up band; recovery is well inside the 0.44 s measured inter-shot gap
    at the empirical 2.15 balls/s ceiling."""
    c = ShooterConfig()
    sh = ShooterSystem(c, 1, TICK_DT)
    d, armed = np.array([3.0]), np.array([True])
    sh.snap_to(d, np.zeros(1), armed)
    before = sh.rpm[0].copy()
    sh.on_shot(0)
    assert sh.rpm[0, 0] / before[0] == 1.0 - c.ball_speed_loss
    assert sh.rpm[0, 1] < sh.rpm[0, 0], "follower must dip deeper than the leader"
    assert not sh.spun_up()[0], "a 12.7% dip must open the IsSpunUp gate"
    ticks = 0
    while not sh.spun_up()[0] and ticks < 100:
        sh.update(d, np.zeros(1), armed)
        ticks += 1
    assert 0.05 < ticks * TICK_DT < 0.44, ticks * TICK_DT


def test_both_wheels_gate_the_shot():
    """IsSpunUp needs BOTH wheels inside the band — a leader-only model under-predicts
    gate-closed time (mechanism_parameters.md §3)."""
    c = ShooterConfig()
    sh = ShooterSystem(c, 1, TICK_DT)
    sh.snap_to(np.array([3.0]), np.zeros(1), np.array([True]))
    sh.rpm[0, 1] -= 2.0 * c.spunup_band_rpm  # follower alone falls out of the band.
    assert abs(sh.setpoint[0] - sh.rpm[0, 0]) < c.spunup_band_rpm
    assert not sh.spun_up()[0]


# --------------------------------------------------------------------------------------
# Turret
# --------------------------------------------------------------------------------------


def _track_at_yaw(omega: float, seconds: float = 2.0, config=None):
    """Hold a world-frame aim while the chassis yaws at ``omega``: the robot-frame target
    moves at -omega. Returns (steady-state |error| rad, peak turret step rad/tick)."""
    c = config or ShooterConfig()
    sh = ShooterSystem(c, 1, TICK_DT)
    target = 0.0
    peak_rate = 0.0
    err = 0.0
    for _ in range(int(seconds / TICK_DT)):
        target -= omega * TICK_DT
        before = sh.turret[0]
        sh.update(np.array([3.0]), np.array([target]), np.array([True]))
        peak_rate = max(peak_rate, abs(float(sh.turret[0] - before)))
        err = abs(float(sh.turret_error()[0]))
    return err, peak_rate


def test_tracking_lag_matches_the_measured_slope():
    """1.66 deg of steady-state error per rad/s of chassis yaw — the number `track_tau` is
    derived from, checked back out of the integrator at three yaw rates."""
    for omega in (0.5, 1.0, 2.0):
        err, _ = _track_at_yaw(omega)
        assert abs(np.degrees(err) / omega - 1.66) < 0.2, (omega, np.degrees(err))


def test_turret_cannot_track_a_76_rad_per_s_chassis_spin():
    """At the chassis' 7.6 rad/s ceiling the turret is rate-saturated at kMaxVelocity
    (4.0 rad/s), so the aim error winds up far past the 4.584 deg feed gate."""
    c = ShooterConfig()
    err, peak_rate = _track_at_yaw(7.6, seconds=0.5)
    assert peak_rate <= c.max_rate * TICK_DT + 1e-9, "turret exceeded kMaxVelocity"
    assert err > 10.0 * c.aim_tolerance, np.degrees(err)


def test_aim_gate_closes_with_chassis_yaw_as_measured():
    """The model-free measured ladder (P(gate open) 0.93 at 0-0.5 rad/s, 0.27-0.29 at
    3.1-5.2, 0.08 at 7.3-9.1) implies the gate is open at low yaw and shut by ~3 rad/s."""
    c = ShooterConfig()
    assert _track_at_yaw(0.4)[0] < c.aim_tolerance
    assert _track_at_yaw(3.5)[0] > c.aim_tolerance
    assert _track_at_yaw(8.0, seconds=0.5)[0] > c.aim_tolerance


def test_turret_slews_instead_of_teleporting():
    """The rig joint is driven by the simulated turret, so a 90 deg re-aim takes time
    rather than appearing in one tick."""
    c = ShooterConfig()
    sh = ShooterSystem(c, 1, TICK_DT)
    d, armed = np.array([3.0]), np.array([True])
    sh.snap_to(d, np.zeros(1), armed)
    sh.update(d, np.array([np.pi / 2]), armed)
    assert abs(float(sh.turret[0])) < c.max_rate * TICK_DT + 1e-9
    for _ in range(60):
        sh.update(d, np.array([np.pi / 2]), armed)
    assert abs(float(sh.turret[0]) - np.pi / 2) < np.radians(0.5)


# --------------------------------------------------------------------------------------
# Shot outcome
# --------------------------------------------------------------------------------------


def test_exit_speed_tracks_the_wheels_and_lands_the_ball_where_it_was_aimed():
    """The exit speed is the ball's, not a probability. At setpoint it drops the ball
    through the opening at the range the wheels were spun for; below setpoint it falls
    short, in proportion."""
    from pwrdrive.core import ballistics

    c = ShooterConfig()
    sh = ShooterSystem(c, 1, TICK_DT)
    rise = 1.8288 - 0.395
    for d in (2.0, 3.0, 4.4, 6.0, 7.9):
        sh.snap_to(np.array([d]), np.zeros(1), np.array([True]))
        v = sh.exit_speed(0, rise)
        t = ballistics.descent_time(0.395, v * np.sin(ballistics.LAUNCH_ELEVATION), 1.8288)
        reach = t * v * np.cos(ballistics.LAUNCH_ELEVATION)
        want = max(d, ballistics.min_descending_range(rise))
        assert abs(reach - want) < 0.02, f"at {d} m the ball lands at {reach:.2f} m"
    sh.snap_to(np.array([4.0]), np.zeros(1), np.array([True]))
    full = sh.exit_speed(0, rise)
    sh.on_shot(0)  # the 12.7% velocity dip the last ball cost
    assert sh.exit_speed(0, rise) < full * 0.9


def test_an_aim_error_misses_by_exactly_the_geometry():
    """A shot released off aim crosses the opening plane displaced by range x sin(error),
    across the shot line. No draw, no seed. This is also why kTurretOffByMs matters: the
    0.08 rad gate it implies keeps the displacement inside the 0.53 m opening out to 6.6 m,
    and stops doing so past that."""
    from pwrdrive.core import ballistics

    rise = 1.8288 - 0.395
    opening_r = 0.52959
    for d in (3.0, 5.0, 6.0, 7.0):
        v = float(ballistics.muzzle_speed(2400.0, 2400.0, d, rise))
        for err in (0.0, 0.04, 0.08):
            v0 = ballistics.launch_velocity(err, v)
            p0 = np.array([0.0, 0.0, 0.395])
            _, _, off = ballistics.opening_pass(p0, v0, (d, 0.0), 1.8288, opening_r)
            assert abs(abs(off[1]) - d * np.sin(err)) < 0.02, (d, err, off)
    # The gate's own tolerance is what keeps a legal shot in, and only out to ~6.6 m.
    assert 0.08 * 6.0 < opening_r < 0.08 * 7.0


def test_a_missed_shot_never_reaches_the_match_fsm():
    """A physical miss resolves without an FSM assessment: it is a ball on the carpet, not
    the hub-inactive miss the driver is told about. Stood off past the flywheel's reach, so
    the ball simply falls short."""
    sim = Sim(_cfg(seed=0, start_pose=(13.8, 6.9, 0.0)))
    sim.reset(0)
    sim.start_match()
    sh = sim._shooting
    result, data = _fire(sim, yaw_rate=0.0)
    assert result is ShotResult.FIRED and data[2] is False
    assert sh.pending_flights()[0].arrival_tick is None
    for t in range(1, 200):
        sh.tick(
            sim._data, t, sim._robot_pose4(), [], np.zeros(1, dtype=bool),
            sim._fsm, sim._rng_shooting,
        )
    assert int(sim._fsm.score.scores[sim._robot_alliance[0]].auto_fuel) == 0
    assert not [e for e in sim._fsm.events if e.kind.value.startswith("FUEL")]


def test_spinning_robot_scores_less_than_a_still_one():
    """The whole point, at the Sim level: the same robot with the same preloads, spun to the
    chassis yaw ceiling, scores nothing — the turret never settles inside the 4.584 deg feed
    gate, so the indexer holds every ball. The transit is long enough that the chassis has
    reached steady yaw before the first ball is ready."""
    mech = MechanismConfig(transit_time=1.5)

    def run(omega: float) -> tuple[int, int]:
        sim = Sim(
            Config(
                seed=0,
                robots=(
                    RobotEntry(
                        name="b0", alliance="blue", control="human", start_pose=IN_ZONE
                    ),
                ),
                fuel=FuelConfig(preload=3),
                mechanism=mech,
                our_intake={"enabled": False},
                match=MatchConfig(practice_mode=False),
            )
        )
        sim.reset(0)
        c = Controls.zeros(1)
        c.chassis[0] = [0.0, 0.0, omega]
        for _ in range(500):
            s = sim.step(c)
        return int(s.match.auto_fuel[1]), int(s.robot_hopper[0])

    still_scored, still_left = run(0.0)
    spun_scored, spun_left = run(np.pi)  # RobotParams.max_omega
    assert (still_scored, still_left) == (3, 0)
    assert (spun_scored, spun_left) == (0, 3)


def test_disabled_shooter_drops_the_mechanism_gates():
    """`shooter.enabled=false` is the ablation control: the two ContinuousShooter gates are
    skipped entirely, so a ball leaves whatever the wheels and turret are doing. The flight
    is still real physics — that is not something the flag can switch off."""
    sim = Sim(_cfg(shooter=ShooterConfig(enabled=False, start_ready=False)))
    sim.reset(0)
    sim.start_match()
    assert not bool(sim._shooting.shooter.spun_up()[0])
    result, _ = _fire(sim, yaw_rate=7.6)
    assert result is ShotResult.FIRED


def test_state_exposes_the_shooter_block():
    """Flywheel RPM, setpoint, spun-up, turret angle and turret error are all on State —
    the policy/HUD observation surface (STATE_SCHEMA_V7)."""
    sim = Sim(_cfg())
    s = sim.reset(0)
    assert s.robot_flywheel_rpm.shape == (1, 2)
    assert s.robot_flywheel_sp.shape == (1,)
    assert s.robot_spun_up.shape == (1,)
    assert s.robot_turret.shape == (1,)
    assert s.robot_turret_err.shape == (1,)
    assert bool(s.robot_spun_up[0]), "start_ready should begin the episode spun up"
    assert s.robot_flywheel_sp[0] > ShooterConfig().base_rpm, "armed setpoint tracks range"
    s2 = sim.step(Controls.zeros(1))
    assert s2.copy().robot_flywheel_rpm is not s2.robot_flywheel_rpm
