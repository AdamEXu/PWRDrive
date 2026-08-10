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


def test_hit_probability_degrades_with_yaw_speed_error_and_range():
    """A perfectly-conditioned shot is certain; each named term strictly degrades it."""
    c = ShooterConfig()
    sh = ShooterSystem(c, 1, TICK_DT)
    sh.snap_to(np.array([3.0]), np.zeros(1), np.array([True]))
    nominal = sh.hit_probability(0, 3.0, 0.0)
    assert nominal == 1.0
    assert sh.hit_probability(0, 3.0, 2.0) < 0.75
    assert sh.hit_probability(0, 3.0, 7.6) < 0.01
    assert sh.hit_probability(0, 7.5, 0.0) < 0.2, "range beyond the regressed band"
    sh.rpm[0] -= 50.0
    assert sh.hit_probability(0, 3.0, 0.0) < nominal


def test_shot_released_while_yawing_misses():
    """End-to-end through ShootingSystem: the same position-legal fire request that always
    scores from a still chassis produces ERRANT flights when released at 4 rad/s of yaw.
    The modelled P(hit) there is 0.28, so this asserts the rate over seeds, not a coin flip;
    an errant ball reaches the hub structure and recirculates but never reaches the FSM."""
    def released(seed: int, omega: float) -> bool:
        sim = Sim(_cfg(seed=seed))
        sim.reset(seed)
        sim.start_match()
        result, data = _fire(sim, yaw_rate=omega)
        assert result is ShotResult.FIRED, "the yaw term degrades the shot, it does not refuse it"
        return bool(data[2])

    assert all(released(s, 0.0) for s in range(6)), "a still, spun-up, aimed shot never misses"
    errant = sum(not released(s, 4.0) for s in range(6))
    assert errant >= 4, errant


def test_errant_shot_never_reaches_the_match_fsm():
    """An errant flight resolves to "not scored" without an FSM assessment: it is a physical
    miss, not the hub-inactive miss the driver is told about."""
    sim = Sim(_cfg(seed=0, shooter=ShooterConfig(sigma_yaw_rate=0.2)))
    sim.reset(0)
    sim.start_match()
    result, data = _fire(sim, yaw_rate=4.0)
    assert result is ShotResult.FIRED and data[2] is False
    fl = sim._shooting.pending_flights()[0]
    for t in range(1, fl.arrival_tick + 2):
        sim._shooting.tick(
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


def test_disabled_shooter_restores_the_old_always_hits_model():
    """`shooter.enabled=false` is the ablation control: no mechanism gate, no accuracy
    draw — a position-legal shot fires and is accurate, whatever the chassis is doing."""
    sim = Sim(_cfg(shooter=ShooterConfig(enabled=False, start_ready=False)))
    sim.reset(0)
    sim.start_match()
    result, data = _fire(sim, yaw_rate=7.6)
    assert result is ShotResult.FIRED
    assert data[2] is True


def test_state_exposes_the_shooter_block():
    """Flywheel RPM, setpoint, spun-up, turret angle and turret error are all on State —
    the policy/HUD observation surface (STATE_SCHEMA_V5)."""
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
