"""Tests for the flow-through mechanism + abstracted shooting (DESIGN §3.6, §3.7, §4;
mechanism rebuild).

The REAL FRC 4765 robot has no hopper and no shoot button: a ball intaked flows through the
"intestine" and AUTO-FIRES out the turret. Balls occasionally jam; intaking another ball
shoves the jammed chain through. This suite covers the rebuilt model:

  * serial-queue auto-fire cadence (preloads leave one pitch apart; no shoot input);
  * jams: a jam blocks until a NEWLY intaked ball closes up on it and shoves, never on a
    timer; the shove has to travel; the shover may jam itself;
  * a held ball is a real object riding the intestine, never a teleport off-field;
  * capture geometry (the live roller capsule) and the approach-angle lobe;
  * the OBSERVABLE feed signals (shot_exit / feed_dry) a policy is allowed to use;
  * unclog (extake reverse-ejects the frontmost path ball);
  * invalid-position dribble-eject (out of zone -> low+slow out the turret, no foul/flight);
  * path capacity; preload = min(preload, path_capacity);
  * shot-validity matrix (zone x LOS x range) via a single FireRequest;
  * flight-time arrival math + recirculation (unchanged);
  * G407 foul path preserved for policy=miss_eject;
  * INTAKE_IMPACT emission with a staged two-robot hit + cumulative counter;
  * manual_fire (F-trigger gating) vs the default auto-fire;
  * AUTO phase gating / G403 / spawn validation (unchanged);
  * default auton collects-and-scores across seeds; determinism bit-exact; schema V7.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from pwrdrive.config.models import (
    Config,
    FuelConfig,
    MatchConfig,
    MechanismConfig,
    RecirculationConfig,
    RobotEntry,
    ShootingConfig,
    ShotPolicy,
)
from pwrdrive.core.fuel import FuelState
from pwrdrive.core.intake import FireRequest, PathState
from pwrdrive.core.match import TICK_DT
from pwrdrive.core.scoring import Alliance, FoulLevel
from pwrdrive.core.shooting import ShotResult
from pwrdrive.core.sim import STATE_SCHEMA_V7, WRIST_CMD_TOP, Controls, Sim

OLD_FIELD = Config().field_file.with_name("rebuilt_2026.toml")

# --------------------------------------------------------------------------------------
# Fixtures / helpers
# --------------------------------------------------------------------------------------


def _blue_cfg(start_pose=(2.5, 4.0, 0.0), shooting=None, mechanism=None, seed=0, control="idle"):
    """A one-robot blue config; robot starts inside the blue ALLIANCE ZONE by default."""
    return Config(
        seed=seed,
        robots=(RobotEntry(name="b0", alliance="blue", control=control, start_pose=start_pose),),
        shooting=shooting or ShootingConfig(),
        mechanism=mechanism or MechanismConfig(),
    )


def _count(state, fuel_state):
    return int((state.fuel_state == int(fuel_state)).sum())


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _fire_front(sim, robot=0, shoot=None, ready=True, with_data=False, vel=None):
    """Force the front path ball to fire THIS tick by issuing a FireRequest directly to the
    ShootingSystem (bypasses the transit timer so one tick exercises the whole path).
    Returns the ShotResult reported for ``robot`` (NONE if no request produced an event), or
    ``(result, data)`` with ``with_data``.

    ``ready`` re-arms the flywheel/turret to the current pose first, so the two mechanism
    gates are open unless a case deliberately closes one."""
    if not sim._fuel.hoppers[robot]:
        return (ShotResult.NONE, ()) if with_data else ShotResult.NONE
    if ready:
        sim._shooting.arm(sim._robot_pose4(), np.ones(sim._n, dtype=np.int64))
    ball = sim._fuel.hoppers[robot][0]
    n = sim._n
    shoot_arr = np.zeros(n, dtype=bool) if shoot is None else np.asarray(shoot, dtype=bool)
    events = sim._shooting.tick(
        sim._data,
        0,
        sim._robot_pose4(),
        [FireRequest(robot=robot, ball=int(ball))],
        shoot_arr,
        sim._fsm,
        sim._rng_shooting,
        vel=vel,
    )
    for e in events:
        if e.robot == robot and e.kind in {r.value for r in ShotResult}:
            return (ShotResult(e.kind), e.data) if with_data else ShotResult(e.kind)
    return (ShotResult.NONE, ()) if with_data else ShotResult.NONE


# --------------------------------------------------------------------------------------
# Transit auto-fire timing
# --------------------------------------------------------------------------------------


def test_preloads_auto_fire_serially_no_shoot_input():
    """Preloads fire out the turret with NO shoot input (there is no shoot button — the
    flow-through mechanism auto-fires), and they leave ONE AT A TIME: the path is a serial
    queue, so the second preload has to travel a ball diameter up the intestine before it
    can reach the muzzle. They land as AUTO fuel.

    A preload is staged AT the feed (the queue front sits on the muzzle), which is where a
    ball loaded through the intake before the match physically ends up, so the AUTO volley
    opens immediately rather than a transit_time in."""
    # Spawn moved (2.5 -> 3.5) toward the hub for the CAD field geometry: the HUB
    # shifted ~0.6 m toward field center (blue hub center now x=4.626), lengthening the
    # turret->hub flight so the auto-fired ball no longer ARRIVED (and scored) inside
    # this test's window from the old x=2.5. x=3.5 keeps the bumper in-zone
    # (x_max 3.957 < 4.0033) and restores a short enough flight to score within window.
    sim = Sim(_blue_cfg(start_pose=(3.5, 4.0345, 0.0), mechanism=MechanismConfig(transit_time=0.6)))
    s = sim.reset(0)
    sim.start_match()
    start = int(s.robot_hopper[0])
    assert start == sim.config.effective_preload  # clamped preload in the path.
    # Queue spacing: one fuel diameter at the feed speed. Nothing can beat that cadence.
    gap_ticks = int(
        sim.config.fuel.diameter / (sim.intake.path_length / 0.6) / TICK_DT
    )
    seen = [start]
    for _ in range(gap_ticks - 1):
        s = sim.step(Controls.zeros(1))
        seen.append(int(s.robot_hopper[0]))
    assert min(seen) >= start - 1, "two preloads left within one queue pitch of each other"
    for _ in range(120):
        s = sim.step(Controls.zeros(1))
    assert int(s.robot_hopper[0]) < start, "preloads did not auto-fire"
    assert int(s.match.auto_fuel[1]) >= 1  # BLUE scored AUTO fuel from the auto-fire.


def test_all_preloads_auto_fire_and_score():
    """All clamped preloads flow through and auto-fire from an in-zone hold, scoring AUTO
    fuel — no shoot control anywhere in the loop."""
    sim = Sim(_blue_cfg())
    sim.reset(0)
    sim.start_match()
    for _ in range(200):
        s = sim.step(Controls.zeros(1))
    assert int(s.robot_hopper[0]) == 0  # path drained.
    assert int(s.match.auto_fuel[1]) == sim.config.effective_preload


# --------------------------------------------------------------------------------------
# Shot-validity matrix (via a forced FireRequest)
# --------------------------------------------------------------------------------------


def test_valid_shot_in_zone_los_clear_fires():
    """In own zone, LOS clear, path non-empty -> a fire request FIRES (ball in flight)."""
    sim = Sim(_blue_cfg())
    sim.reset(0)
    sim.start_match()
    assert _fire_front(sim) is ShotResult.FIRED


def test_out_of_zone_still_launches_but_does_not_score():
    """The real robot has no position interlock: out of the alliance zone it shoots anyway.
    G407 (manual p65) makes the shot not COUNT, and that is the whole difference."""
    sim = Sim(_blue_cfg(start_pose=(8.0, 4.0345, 0.0)))  # field center, neutral zone.
    sim.reset(0)
    sim.start_match()
    pose4 = sim._robot_pose4()
    assert not sim._shooting._bumper_in_alliance_zone(pose4, 0)
    assert _fire_front(sim) is ShotResult.FIRED
    assert sim._shooting.in_flight_count == 1
    flight = sim._shooting.pending_flights()[0]
    assert flight.score is False, "an out-of-zone launch must not be scoring-eligible"
    # No foul under the default (refuse) policy.
    assert len(sim._fsm.score.scores[Alliance.RED].foul_credits) == 0


def test_range_is_the_flywheel_saturating_not_a_gate():
    """There is no range gate. Past the max-RPM clamp the wheels simply cannot throw the ball
    far enough, and it falls short — which is what a real shooter does."""
    from pwrdrive.core import ballistics

    sim = Sim(_blue_cfg())
    sim.reset(0)
    sh = sim._shooting
    rise = sh._sc.hub_opening_z - 0.4
    v_max = float(ballistics.muzzle_speed(3000.0, 3000.0, (3000.0 - 1928.0) / 135.0, rise))
    reach = ballistics.descent_time(0.4, v_max * np.sin(ballistics.LAUNCH_ELEVATION), sh._sc.hub_opening_z)
    reach *= v_max * np.cos(ballistics.LAUNCH_ELEVATION)
    assert 7.0 < reach < 9.0, f"saturated reach {reach:.2f} m is not a plausible max range"
    # A robot standing further out than that still shoots, and the ball lands short: the
    # setpoint is clamped to max_rpm, so the range it is calibrated for stops growing.
    sh.shooter.setpoint[:] = 3000.0
    sh.shooter.rpm[:] = 3000.0
    assert sh.shooter.exit_speed(0, rise) == v_max


def test_another_robot_on_the_line_does_not_block_the_shot():
    """There is no LOS gate anywhere in the robot code, and a 60 deg launch arcs over a
    0.5 m robot regardless. A robot parked between shooter and hub changes nothing."""
    cfg = Config(
        seed=0,
        robots=(
            RobotEntry(name="b0", alliance="blue", control="idle", start_pose=(2.5, 4.0345, 0.0)),
            RobotEntry(name="b1", alliance="blue", control="idle", start_pose=(3.3, 4.0345, 0.0)),
        ),
    )
    sim = Sim(cfg)
    sim.reset(0)
    sim.start_match()
    assert _fire_front(sim, robot=0) is ShotResult.FIRED
    flight = sim._shooting.pending_flights()[0]
    assert flight.arrival_tick is not None, "the shot should still go in over the other robot"


def test_ball_leaves_the_muzzle_along_the_turret():
    """Requirement: the ball leaves the turret's actual muzzle pose, in the direction the
    turret is actually pointing. Not the chassis heading, not the hub bearing."""
    sim = Sim(_blue_cfg(start_pose=(2.5, 6.5, 1.1)))
    sim.reset(0)
    sim.start_match()
    pose4 = sim._robot_pose4()
    p0, azimuth = sim._shooting.muzzle(pose4, 0)
    turret = float(sim._shooting.shooter.turret[0])
    assert abs(_wrap(azimuth - (pose4[0, 3] + turret))) < 1e-9
    assert _fire_front(sim) is ShotResult.FIRED
    fl = sim._shooting.pending_flights()[0]
    assert np.allclose(fl.p0, p0)
    launch_az = np.arctan2(fl.v0[1], fl.v0[0])
    assert abs(_wrap(launch_az - azimuth)) < 1e-9
    assert fl.v0[2] > 0.0, "the ball must leave with an upward component"


def test_a_launched_ball_is_a_visible_object_the_whole_way():
    """It must never be parked off-field mid-flight: the ball's own qpos has to trace the
    arc, above the carpet and inside the field, from the muzzle until it lands or goes in."""
    sim = Sim(_blue_cfg())
    sim.reset(0)
    sim.start_match()
    assert _fire_front(sim) is ShotResult.FIRED
    ball = sim._shooting.pending_flights()[0].ball
    seen = []
    for _ in range(90):
        sim.step(Controls.zeros(1))
        live = [f for f in sim._shooting.pending_flights() if f.ball == ball]
        if not live or live[0].scored is not None or live[0].done:
            break
        seen.append(sim._fuel.positions(sim._data)[ball].copy())
    assert len(seen) >= 10, "the ball spent no measurable time visibly in the air"
    arc = np.array(seen)
    assert arc[:, 2].min() > 0.0, "a ball in flight was parked below the carpet"
    assert arc[:, 2].max() > 1.5, "the arc never climbed toward the hub opening"
    assert (0.0 < arc[:, 0]).all() and (arc[:, 0] < sim._field.length).all()


def test_a_missed_shot_lands_on_the_field_and_can_be_collected():
    """A shot that does not go in is handed back to physics on the way down: it becomes
    loose IN_PLAY fuel somewhere on the carpet, not a hub recirculation."""
    # Stood off past the range the flywheel can serve, on a lane that clears the opposing
    # hub tower: rpm clamps at max, so the ball is thrown for 7.9 m and the hub is 9.6 m
    # away. It falls short. No gate refuses it — the real robot has no idea it cannot reach.
    sim = Sim(_blue_cfg(start_pose=(13.8, 6.9, 0.0)))
    sim.reset(0)
    sim.start_match()
    sh = sim._shooting
    assert sh._turret_distance_to_hub(sim._robot_pose4(), 0) > 8.5
    assert _fire_front(sim) is ShotResult.FIRED
    fl = sh.pending_flights()[0]
    assert fl.arrival_tick is None, "a shot past the flywheel's reach must not arrive"
    assert fl.miss_off[0] < -0.5, "the miss should be recorded as SHORT along the shot line"
    ball = fl.ball
    for _ in range(200):
        sim.step(Controls.zeros(1))
        if sim._fuel.state[ball] == FuelState.IN_PLAY:
            break
    assert sim._fuel.state[ball] == FuelState.IN_PLAY
    pos = sim._fuel.positions(sim._data)[ball]
    assert pos[2] > 0.0 and 0.0 < pos[0] < sim._field.length


def test_the_only_reasons_a_ball_is_held_are_the_two_in_the_robot_code():
    """ContinuousShooter.java:115-120 has exactly two gates. Nothing else may hold a ball."""
    sim = Sim(_blue_cfg())
    sim.reset(0)
    sim.start_match()
    sh = sim._shooting
    sh.arm(sim._robot_pose4(), np.ones(1, dtype=np.int64))
    sh.shooter.rpm[:] = 0.0  # wheels stopped -> !isShooterSpunUp()
    assert _fire_front(sim, ready=False, with_data=True) == (ShotResult.HELD, ("spinup",))
    sh.shooter.rpm[:] = sh.shooter.setpoint[:, None]
    sh.shooter.turret[0] = sh.shooter.turret_target[0] + 1.0  # aim time left > 20 ms
    assert _fire_front(sim, ready=False, with_data=True) == (ShotResult.HELD, ("aim",))


# --------------------------------------------------------------------------------------
# manual_fire gate
# --------------------------------------------------------------------------------------


def test_manual_fire_holds_until_trigger():
    """With shooting.manual_fire=True a ready ball HOLDS until Controls.shoot is asserted."""
    sim = Sim(_blue_cfg(shooting=ShootingConfig(manual_fire=True)))
    sim.reset(0)
    sim.start_match()
    # No trigger: the ready front ball is held.
    assert _fire_front(sim, shoot=[False]) is ShotResult.HELD
    # Trigger asserted: it fires.
    assert _fire_front(sim, shoot=[True]) is ShotResult.FIRED


def test_manual_fire_full_loop_needs_trigger():
    """End-to-end: with manual_fire, holding no trigger through AUTO scores nothing; the path
    stays full (nothing auto-fired). (Contrast test_all_preloads_auto_fire_and_score.)"""
    cfg = _blue_cfg(shooting=ShootingConfig(manual_fire=True))
    storing = cfg.robots[0].model_copy(update={"stores_balls": True})
    sim = Sim(cfg.model_copy(update={"robots": (storing,)}))
    s = sim.reset(0)
    sim.start_match()
    start = int(s.robot_hopper[0])
    for _ in range(200):
        s = sim.step(Controls.zeros(1))  # shoot flag never set.
    assert int(s.robot_hopper[0]) == start  # nothing fired.
    assert int(s.match.auto_fuel[1]) == 0


# --------------------------------------------------------------------------------------
# Jams + shove-through
# --------------------------------------------------------------------------------------


def _jam_rig(**mech_kwargs):
    """A one-robot in-zone sim with an empty path, for hand-staging jam chains."""
    mech = MechanismConfig(
        path_capacity=3,
        transit_time=0.2,
        jam_intake_rate=0.0,
        jam_end_rate=0.0,
        **mech_kwargs,
    )
    cfg = Config(
        seed=0,
        robots=(
            RobotEntry(name="b0", alliance="blue", control="idle", start_pose=(2.5, 4.0, 0.0)),
        ),
        fuel=FuelConfig(preload=0),
        mechanism=mech,
    )
    sim = Sim(cfg)
    sim.reset(0)
    sim.start_match()
    return sim


def _stage_jam_at_end(sim, n_extra: int) -> list[int]:
    """Capture a jammed ball at the intestine end plus ``n_extra`` balls queued behind it,
    each in contact with the one ahead. Returns the ball ids front-to-back."""
    from pwrdrive.core.intake import PathState as _PS

    intake, fuel = sim._intake, sim.fuel
    pitch = sim.config.fuel.diameter
    ids = [int(b) for b in np.flatnonzero(fuel.state == int(FuelState.IN_PLAY))[: 1 + n_extra]]
    for k, b in enumerate(ids):
        intake._capture_into_path(sim._data, b, 0, tick=0, rng=sim._rng)
        intake._s[b] = intake.path_length - k * pitch
    intake._path_state[ids[0]] = _PS.JAMMED_END
    return ids


def test_jam_blocks_the_path_until_a_new_ball_shoves_it_through():
    """A jammed ball blocks the path; a ball intaked AFTER the jam formed, driven up against
    it, shoves it through (it fires) — and here always jams itself in turn
    (jam_shover_rate=1.0), which is Adam's "sometimes the shovy ball then gets stuck"."""
    sim = _jam_rig(jam_shover_rate=1.0)
    intake = sim._intake
    enabled = np.ones(1, dtype=bool)
    b0, b1 = _stage_jam_at_end(sim, n_extra=1)
    assert intake.jammed_count(0) == 1
    assert not intake._collect_fire_requests(1, enabled), "a jammed front ball must block"

    intake._resolve_shove(0, sim._rng)
    intake._advance_queue(0, sim._rng)
    assert intake.path_state(b0) is PathState.READY  # front was shoved through.
    assert intake.path_state(b1) is PathState.JAMMED_END  # shover jammed itself.
    reqs = intake._collect_fire_requests(2, enabled)
    assert reqs and reqs[0].ball == b0
    assert _fire_front(sim, robot=0) is ShotResult.FIRED


def test_a_jam_never_clears_itself_no_matter_how_long_the_path_sits():
    """Adam's ground truth is that a jam needs ANOTHER ball intaked to clear it. The old
    model cleared any jam for free once the path held two balls and a two-tick cooldown had
    elapsed — no driver input at all. Here two balls sit behind a jam for 15 s: the balls
    already in the path when it formed have no shove in them, so nothing moves."""
    sim = _jam_rig(jam_shover_rate=0.0)
    intake = sim._intake
    b0, b1, b2 = _stage_jam_at_end(sim, n_extra=2)
    intake._shover[:] = -1  # these three were all in the path before the jam formed.
    for t in range(750):
        intake._resolve_shove(0, sim._rng)
        intake._advance_queue(0, sim._rng)
        assert not intake._collect_fire_requests(t, np.ones(1, dtype=bool))
    assert intake.path_state(b0) is PathState.JAMMED_END
    assert intake.jammed_count(0) == 1
    assert sim.fuel.hoppers[0] == [b0, b1, b2]


def test_the_shove_has_to_travel_up_the_intestine_first():
    """A ball intaked at the mouth cannot shove a jam at the far end of the path until it has
    physically closed up against it — the queue has real length, so the shove is late by the
    transit distance, not instant."""
    sim = _jam_rig(jam_shover_rate=0.0)
    intake = sim._intake
    pitch = sim.config.fuel.diameter
    b0 = _stage_jam_at_end(sim, n_extra=0)[0]
    intake._shover[:] = -1
    # A fresh capture enters at the mouth, a full path length behind the jam.
    b1 = int(np.flatnonzero(sim.fuel.state == int(FuelState.IN_PLAY))[0])
    intake._capture_into_path(sim._data, b1, 0, tick=0, rng=sim._rng)
    assert intake.path_s(b1) == 0.0
    ticks = 0
    while intake.path_state(b0) is PathState.JAMMED_END and ticks < 500:
        intake._resolve_shove(0, sim._rng)
        intake._advance_queue(0, sim._rng)
        ticks += 1
    assert intake.path_state(b0) is PathState.READY, "the shove never landed"
    # It had to cover path_length - pitch at the feed speed to reach the jam.
    expected = (intake.path_length - pitch) / (intake.path_length / 0.2) / TICK_DT
    assert ticks >= expected - 1, f"shove landed in {ticks} ticks, travel needs {expected:.1f}"


# --------------------------------------------------------------------------------------
# The ball stays a real object, and the path is a serial queue
# --------------------------------------------------------------------------------------


def test_a_carried_ball_is_inside_the_robot_the_whole_way_through():
    """The headline complaint: the ball used to vanish to an off-field slot below the carpet
    from capture until it re-emerged from the hub. Now a held ball is at a real point on the
    intestine polyline, above the carpet and within a robot's length of its owner, every tick
    it is aboard — and it monotonically approaches the turret."""
    from pwrdrive.core.model import PARK_Z

    # On the neutral pile with shooting off, so real captures happen and the balls stay
    # aboard long enough to watch them ride the intestine.
    cfg = Config(
        seed=0,
        robots=(RobotEntry(name="r0", start_pose=(6.5, 4.0345, 0.0)),),
        fuel=FuelConfig(preload=0),
        shooting=ShootingConfig(enabled=False),
    )
    sim = Sim(cfg)
    s = sim.reset(7)
    c = Controls.zeros(1)
    c.chassis[0] = [1.2, 0.0, 0.0]
    c.intake_active[0] = True
    reach = sim.config.robot_params.bumper_length  # generous: mouth to muzzle is well under.
    seen = 0
    prev: dict[int, float] = {}
    for _ in range(250):
        s = sim.step(c)
        for b in np.flatnonzero(s.fuel_state == int(FuelState.HOPPERED)):
            p = s.fuel_pos[b]
            assert p[2] > 0.0, f"ball {b} is below the carpet (z={p[2]:.3f}, PARK_Z={PARK_Z})"
            assert float(np.hypot(*(p[:2] - s.robot_pose[0, :2]))) < reach
            sb = sim.intake.path_s(int(b))
            assert sb is not None and sb >= prev.get(int(b), -1e9) - 1e-9, "ball ran backwards"
            prev[int(b)] = sb
            seen += 1
    assert seen > 100, "no held ball was observed; the test never exercised the path"
    assert max(prev.values()) > 0.5 * sim.intake.path_length, "nothing transited the path"


def test_the_queue_is_serial_not_parallel_timers():
    """Balls in the path keep at least one fuel diameter between them and never swap order —
    the old model ran every ball on its own independent timer, so two captured a tick apart
    both completed a transit a tick apart no matter how full the path was."""
    cfg = Config(
        seed=0,
        robots=(RobotEntry(name="r0", start_pose=(6.5, 4.0345, 0.0)),),
        fuel=FuelConfig(preload=0),
        shooting=ShootingConfig(enabled=False),
    )
    sim = Sim(cfg)
    sim.reset(7)
    pitch = cfg.fuel.diameter
    c = Controls.zeros(1)
    c.chassis[0] = [1.2, 0.0, 0.0]
    c.intake_active[0] = True
    checked = 0
    for _ in range(250):
        sim.step(c)
        coords = [sim.intake.path_s(b) for b in sim.fuel.hoppers[0]]
        assert coords == sorted(coords, reverse=True), "queue order broke (a ball passed one)"
        for a, b in zip(coords, coords[1:], strict=False):
            assert a - b >= pitch - 1e-6, f"balls overlapped in the queue: {a:.3f} vs {b:.3f}"
            checked += 1
    assert checked > 0, "the path never held two balls; nothing was tested"


# --------------------------------------------------------------------------------------
# Capture geometry + approach angle
# --------------------------------------------------------------------------------------


@pytest.mark.old_intake
def test_capture_reach_is_the_live_roller_not_a_fixed_forward_box():
    """Capture is a contact test against the intake collider at its CURRENT wrist angle, so
    the same ball resting on the carpet dead ahead is reachable deployed and unreachable at
    the MID idle setpoint and stowed — the reach follows the arm.

    The MID margin is only 19 mm, which is why ``capture_reach`` is 0: a few centimetres of
    generosity there would hand back the "intakes with the wrist up" behaviour that
    ``_wrist_down`` gating exists to prevent."""
    from pwrdrive.core.intake import _dist_to_segment

    sim = Sim(_blue_cfg())
    mc = sim.config.mechanism
    ball = np.array([sim.config.intake.capture_center]).reshape(1, 3)  # carpet, dead centre.
    grab = sim._intake._grab_dist
    reach = {}
    poses = (("bottom", mc.wrist_u_bottom), ("mid", mc.wrist_u_mid), ("top", mc.wrist_u_top))
    for name, u in poses:
        a, b = sim.intake.roller_segment(u)
        reach[name] = float(_dist_to_segment(ball, a, b)[0])
    assert reach["bottom"] <= grab, f"deployed roller cannot reach the mouth ({reach})"
    assert reach["mid"] > grab, f"MID idle still reaches the carpet ({reach})"
    assert reach["top"] > grab, f"stowed roller still reaches the carpet ({reach})"


def test_capture_falls_off_with_approach_angle():
    """Approach ANGLE, not just speed: a strafe sweeps a ball along the roller bar and out
    the side rather than into the intestine, and backing away captures nothing."""
    sim = Sim(_blue_cfg())
    v = 1.0
    straight, _ = sim.intake.approach_rates(v, 0.0)
    crab, _ = sim.intake.approach_rates(v * np.cos(np.pi / 4), v * np.sin(np.pi / 4))
    strafe, _ = sim.intake.approach_rates(0.0, v)
    backing, _ = sim.intake.approach_rates(-v, 0.0)
    assert straight > crab > strafe, (straight, crab, strafe)
    assert strafe == 0.0 and backing == 0.0
    # Standing still has no approach direction, so no angle penalty is applied — but the
    # slow-approach jam penalty is what bites there instead.
    _, jam_still = sim.intake.approach_rates(0.0, 0.0)
    _, jam_moving = sim.intake.approach_rates(v, 0.0)
    assert jam_still > jam_moving


# --------------------------------------------------------------------------------------
# What a policy is allowed to see
# --------------------------------------------------------------------------------------


def test_feed_dry_counts_only_while_intaking_and_resets_on_a_turret_exit():
    """``robot_feed_dry`` is the observable jam signal: ticks the roller has run deployed
    with nothing leaving the turret. It must be zero whenever the intake is off (so it never
    accumulates from idling) and must reset the tick a ball exits."""
    sim = Sim(_blue_cfg(start_pose=(3.5, 4.0345, 0.0)))
    s = sim.reset(0)
    sim.start_match()
    c = Controls.zeros(1)
    c.intake_active[0] = True
    exits = 0
    for _ in range(200):
        prev = int(s.robot_feed_dry[0])
        s = sim.step(c)
        now = int(s.robot_feed_dry[0])
        if bool(s.robot_shot_exit[0]):
            assert now == 0, "a turret exit must reset the dry counter"
            exits += 1
        elif bool(s.robot_intake_down[0]):
            assert now == prev + 1, (prev, now)
    assert exits > 0, "nothing ever left the turret; the reset path was not exercised"
    for _ in range(40):  # intake released: the counter must not keep accumulating.
        s = sim.step(Controls.zeros(1))
        assert int(s.robot_feed_dry[0]) == 0


def test_jam_never_permanently_blocks_with_intake():
    """Adam: "nothing intaking another ball doesn't fix". Driving the pile with intake on,
    even with high jam rates, still eventually clears balls out (the path never dead-locks
    forever). Over a long intake run, the robot scores nonzero fuel despite jams."""
    mech = MechanismConfig(
        path_capacity=3,
        transit_time=0.3,
        jam_intake_rate=0.5,
        jam_end_rate=0.5,
        jam_shover_rate=0.3,
    )
    # Robot in its own zone on the near pile so it keeps intaking + shoving through.
    sim = Sim(_blue_cfg(start_pose=(3.6, 4.0345, 0.0), mechanism=mech))
    sim.reset(0)
    sim.start_match()
    c = Controls.zeros(1)
    c.chassis[0] = [0.4, 0.0, 0.0]  # creep forward into the pile edge.
    c.intake_active[0] = True
    for _ in range(400):
        s = sim.step(c)
    # Despite jams, the shove-through mechanism kept fuel moving out the turret.
    assert int(s.match.auto_fuel[1]) + int(s.match.teleop_fuel[1]) >= 1


# --------------------------------------------------------------------------------------
# Unclog (extake) + dribble distinct from extake in the event stream
# --------------------------------------------------------------------------------------


def test_extake_unclogs_the_ball_nearest_the_mouth():
    """Extake (X = the real Unclog) runs the roller and the index in REVERSE
    (`IntakeCommand.java:71-72`, `ContinuousShooter.java:110-112`), so the column is driven
    back toward the intake and the ball nearest the MOUTH is the one that comes out —
    never the one at the muzzle end, which would have to travel the whole intestine
    backwards to get there. Rate-limited. Out of zone so the preloads don't fire first."""
    sim = Sim(_blue_cfg(start_pose=(8.0, 4.0, 0.0)))
    s = sim.reset(0)
    start = int(s.robot_hopper[0])
    assert start >= 2, "need at least two balls for 'which end' to mean anything"
    muzzle_end, mouth_end = sim._fuel.hoppers[0][0], sim._fuel.hoppers[0][-1]
    c = Controls.zeros(1)
    c.extake[0] = True
    s = sim.step(c)
    assert int(s.robot_hopper[0]) == start - 1
    assert s.fuel_state[mouth_end] == int(FuelState.IN_PLAY)
    assert s.fuel_owner[mouth_end] == -1
    assert s.fuel_state[muzzle_end] == int(FuelState.HOPPERED), "the muzzle-end ball teleported"


def test_an_out_of_zone_launch_is_a_launch_not_an_extake():
    """Out of the zone the ball still LEAVES THE MUZZLE — the real robot has no interlock.
    The recording stream must show that as a FIRED launch, never as an EXTAKE (the driver's
    Unclog), and never as a ball quietly spat back onto the carpet next to the robot."""
    sim = Sim(_blue_cfg(start_pose=(8.0, 4.0, 0.0), mechanism=MechanismConfig(transit_time=0.1)))
    sim.reset(0)
    sim.start_match()
    kinds: set[str] = set()
    for _ in range(60):
        sim.step(Controls.zeros(1))
        for e in sim.last_events:
            k = getattr(e, "kind", None)
            if k:
                kinds.add(k)
    assert "FIRED" in kinds
    assert "EXTAKE" not in kinds, "a launch must not be mis-tagged as an EXTAKE"


# --------------------------------------------------------------------------------------
# Path capacity + preload = min rule
# --------------------------------------------------------------------------------------


def test_preload_clamped_to_path_capacity():
    """preload = min(config preload, path_capacity). A config asking for 8 with capacity 3
    loads 3 into the path; the other 5 stage in the neutral zone (fixed pool)."""
    cfg = _blue_cfg(mechanism=MechanismConfig(path_capacity=3))
    assert cfg.fuel.preload == 8  # default config ceiling.
    assert cfg.effective_preload == 3
    sim = Sim(cfg)
    s = sim.reset(0)
    assert int(s.robot_hopper[0]) == 3
    assert (s.fuel_state == int(FuelState.HOPPERED)).sum() == 3


def test_path_capacity_two():
    """A path_capacity of 2 clamps the preload to 2."""
    cfg = _blue_cfg(mechanism=MechanismConfig(path_capacity=2))
    sim = Sim(cfg)
    s = sim.reset(0)
    assert int(s.robot_hopper[0]) == 2


# --------------------------------------------------------------------------------------
# Flight-time arrival math + recirculation (unchanged)
# --------------------------------------------------------------------------------------


def test_arrival_tick_is_the_balls_own_flight_not_a_schedule():
    """The arrival tick is when the ARC crosses the opening plane, computed from the launch
    velocity — not `flight_a * d + flight_b`, which is the robot's lead-compensation model
    and is about 1.5x longer than the ball is actually in the air."""
    from pwrdrive.core import ballistics

    sc = ShootingConfig()
    sim = Sim(_blue_cfg(shooting=sc))
    sim.reset(0)
    sim.start_match()
    pose4 = sim._robot_pose4()
    d = sim._shooting._turret_distance_to_hub(pose4, 0)
    _fire_front(sim)
    flights = sim._shooting.pending_flights()
    assert len(flights) == 1
    fl = flights[0]
    t_arrive = ballistics.descent_time(fl.p0[2], fl.v0[2], sc.hub_opening_z)
    assert fl.arrival_tick == max(1, int(round(t_arrive / TICK_DT)))
    robot_model = sc.flight_a * d + sc.flight_b
    assert t_arrive < robot_model, "the robot's flyTime model should over-estimate the flight"


def test_recirculation_returns_ball_in_play_at_hub_exit():
    """After the processing delay, an in-flight ball recirculates to IN_PLAY near a blue hub
    base exit, in the neutral zone."""
    rc = RecirculationConfig(processing_delay=0.2)
    sim = Sim(
        Config(
            seed=0,
            robots=(
                RobotEntry(name="b0", alliance="blue", control="idle", start_pose=(2.5, 4.0, 0.0)),
            ),
            recirculation=rc,
            match=MatchConfig(practice_mode=False),
        )
    )
    s = sim.reset(0)
    n_in_play_0 = _count(s, FuelState.IN_PLAY)
    exits, _ = sim._shooting._hub_exits["blue"]
    seen_flight = False
    for _ in range(120):
        s = sim.step(Controls.zeros(1))
        if _count(s, FuelState.IN_FLIGHT) > 0:
            seen_flight = True
    assert seen_flight
    assert _count(s, FuelState.IN_PLAY) >= n_in_play_0 - 1
    in_play_xy = s.fuel_pos[s.fuel_state == int(FuelState.IN_PLAY)][:, :2]
    dmin = min(float(np.min(np.linalg.norm(in_play_xy - ex[:2], axis=1))) for ex in exits)
    assert dmin < 2.0


def test_missed_shot_still_recirculates():
    """A ball arriving at an INACTIVE hub scores 0 but still recirculates (it physically went
    in). RED leads AUTO -> RED hub inactive in SHIFT1; a RED auto-fire in SHIFT1 misses but
    recirculates."""
    rc = RecirculationConfig(processing_delay=0.2)
    sim = Sim(
        Config(
            seed=0,
            robots=(
                RobotEntry(
                    name="r0", alliance="red", control="idle", start_pose=(14.0, 4.0, 3.14159)
                ),
            ),
            recirculation=rc,
            match=MatchConfig(practice_mode=False),
        )
    )
    sim.reset(0)
    from pwrdrive.core.scoring import Period

    sim._fsm.score.add_fuel(Alliance.RED, Period.AUTO, 5)  # RED leads AUTO -> hub inactive.
    for _ in range(1700):
        s = sim.step(Controls.zeros(1))
    exits, _ = sim._shooting._hub_exits["red"]
    in_play_xy = s.fuel_pos[s.fuel_state == int(FuelState.IN_PLAY)][:, :2]
    dmin = min(float(np.min(np.linalg.norm(in_play_xy - ex[:2], axis=1))) for ex in exits)
    assert dmin < 2.0


# --------------------------------------------------------------------------------------
# G407 foul path preserved for policy=miss_eject
# --------------------------------------------------------------------------------------


def test_g407_foul_in_miss_eject_mode():
    """policy=miss_eject + an out-of-zone launch -> the ball flies AND a MAJOR foul is
    credited to the OPPONENT of the violator (manual Table 6-6)."""
    sim = Sim(
        _blue_cfg(start_pose=(8.0, 4.0, 0.0), shooting=ShootingConfig(policy=ShotPolicy.MISS_EJECT))
    )
    sim.reset(0)
    sim.start_match()
    ball = sim._fuel.hoppers[0][0]
    events = sim._shooting.tick(
        sim._data,
        0,
        sim._robot_pose4(),
        [FireRequest(robot=0, ball=int(ball))],
        np.array([False]),
        sim._fsm,
        sim._rng_shooting,
    )
    kinds = {e.kind for e in events if e.robot == 0}
    assert ShotResult.FIRED.value in kinds
    assert "FOUL_G407" in kinds
    red_fouls = sim._fsm.score.scores[Alliance.RED].foul_credits
    assert len(red_fouls) == 1 and red_fouls[0].level is FoulLevel.MAJOR
    assert len(sim._fsm.score.scores[Alliance.BLUE].foul_credits) == 0


def test_g407_no_foul_in_default_refuse_mode():
    """Under the default (refuse) policy an out-of-zone launch flies with NO foul."""
    sim = Sim(_blue_cfg(start_pose=(8.0, 4.0, 0.0)))
    sim.reset(0)
    sim.start_match()
    assert _fire_front(sim) is ShotResult.FIRED
    assert len(sim._fsm.score.scores[Alliance.RED].foul_credits) == 0


# --------------------------------------------------------------------------------------
# INTAKE_IMPACT emission (deliverable 7)
# --------------------------------------------------------------------------------------


def test_intake_impact_emitted_on_two_robot_hit():
    """A robot driving its DEPLOYED intake into another robot emits INTAKE_IMPACT
    (tick, victim, aggressor, impulse) and bumps the victim's cumulative counter. The victim
    is whoever owns the intake collider that was hit; the aggressor is the other robot, or
    -1 for field geometry. The recorded impulse is mass * closing speed, so it is at least
    mass * impact_v_free = 57 * 1.2 = 68 N.s by construction.

    One event per contact EPISODE, not per tick: a robot leaning on what it hit must not
    emit forever."""
    cfg = Config(
        seed=0,
        robots=(
            RobotEntry(name="b0", alliance="blue", control="idle", start_pose=(2.4, 1.6, 1.571)),
            RobotEntry(name="r0", alliance="red", control="idle", start_pose=(2.4, 4.0, 0.0)),
        ),
    )
    sim = Sim(cfg)
    s = sim.reset(0)
    impacts = 0
    pairs: set[tuple[int, int]] = set()
    for _ in range(120):
        c = Controls.zeros(2)
        c.chassis[0] = [0.0, 3.5, 0.0]  # blue rams red (blue's intake is deployed).
        c.intake_active[0] = True
        s = sim.step(c)
        for e in sim.last_events:
            if getattr(e, "kind", None) == "INTAKE_IMPACT":
                impacts += 1
                pairs.add((int(e.data[0]), int(e.data[1])))
                assert int(e.data[2]) >= 68  # mass * impact_v_free, N.s
    assert (0, 1) in pairs, f"blue's intake never registered a hit on red (saw {pairs})"
    assert impacts < 60, "INTAKE_IMPACT fired per tick, not per contact episode"
    assert int(s.robot_intake_impacts[0]) + int(s.robot_intake_impacts[1]) == impacts
    assert float(s.robot_intake_damage[0]) > 0.0  # a 3.5 m/s ram is not free.


def test_no_intake_impact_when_intake_stowed():
    """A retracted intake is a hard defence target: at TOP the roller sits inside the bumper
    footprint (x <= 0.30 m against a 0.457 m bumper half-length) and above the 0.5 m robot
    collision box, so nothing at robot height can reach it. That is the whole point of the
    TOP position, and here it is a geometric fact rather than a flag.

    Retracting costs 2.6 s of real travel: the arm rests on its hard stop at u = 0.005
    whenever it is unpowered, so a robot commanded nothing starts a match deployed."""
    cfg = Config(
        seed=0,
        robots=(
            RobotEntry(name="b0", alliance="blue", control="idle", start_pose=(2.0, 4.0, 0.0)),
            RobotEntry(name="r0", alliance="red", control="idle", start_pose=(4.5, 4.0, 0.0)),
        ),
        fuel=FuelConfig(preload=0),
    )
    sim = Sim(cfg)
    sim.reset(0)
    stow = Controls.zeros(2)
    stow.wrist_cmd[0] = WRIST_CMD_TOP
    for _ in range(160):  # 3.2 s: BOTTOM -> TOP is a 2.6 s transit
        sim.step(stow)
    assert bool(sim.state().robot_intake_down[0]) is False
    seen = 0
    for _ in range(120):
        c = Controls.zeros(2)
        c.wrist_cmd[0] = WRIST_CMD_TOP
        c.chassis[0] = [3.5, 0.0, 0.0]  # ram, but intake stowed.
        s = sim.step(c)
        seen += sum(1 for e in sim.last_events if getattr(e, "kind", None) == "INTAKE_IMPACT")
    assert seen == 0
    assert int(s.robot_intake_impacts[0]) == 0
    assert float(s.robot_intake_damage[0]) == 0.0


# --------------------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------------------


def test_determinism_with_mechanism():
    """Two identical scripted sessions with the flow-through mechanism active (captures,
    jams, shoves, auto-fires, recirculations) are bit-identical (DESIGN §3.1)."""
    from pwrdrive.control.scripted import ScriptedSource, observe_from_state

    def run():
        cfg = Config(
            seed=11,
            robots=(
                RobotEntry(
                    name="b0", alliance="blue", control="scripted", start_pose=(2.8, 4.0, 0.0)
                ),
                RobotEntry(
                    name="r0", alliance="red", control="scripted", start_pose=(13.75, 4.0, 3.14159)
                ),
            ),
            match=MatchConfig(practice_mode=False),
            recirculation=RecirculationConfig(processing_delay=0.5),
            mechanism=MechanismConfig(jam_intake_rate=0.2, jam_end_rate=0.2),
        )
        sim = Sim(cfg)
        s = sim.reset(11)
        srcs = [ScriptedSource(cfg.robot_params, a, cfg.field_file) for a in ("blue", "red")]
        checkpoints = []
        for t in range(400):
            c = Controls.zeros(2)
            for i, src in enumerate(srcs):
                src.observe(observe_from_state(s, i))
                cmd = src.poll()
                c.chassis[i] = [cmd.vx, cmd.vy, cmd.omega]
                c.intake_active[i] = cmd.intake_active
                c.extake[i] = cmd.extake
                c.shoot[i] = cmd.shoot
            s = sim.step(c)
            if t % 100 == 99:
                checkpoints.append(sim._data.qpos.tobytes() + sim._data.qvel.tobytes())
        return checkpoints, s

    a_cp, a_s = run()
    b_cp, b_s = run()
    assert a_cp == b_cp
    assert a_s.fuel_state.tobytes() == b_s.fuel_state.tobytes()
    assert a_s.robot_intake_impacts.tobytes() == b_s.robot_intake_impacts.tobytes()
    assert a_s.match.match_points.tobytes() == b_s.match.match_points.tobytes()


def test_determinism_root_stream_unperturbed_by_shooting():
    """Spawning the shooting/chute child streams must not change the fuel-staging root draws:
    shooting disabled vs enabled produce the same staged layout at reset."""
    base = Config(
        seed=5,
        robots=(
            RobotEntry(name="b0", alliance="blue", control="idle", start_pose=(2.5, 4.0, 0.0)),
        ),
    )
    s1 = Sim(base).reset(5)
    s2 = Sim(
        Config(seed=5, robots=base.robots, shooting=ShootingConfig(enabled=False))
    ).reset(5)
    assert s1.fuel_pos.tobytes() == s2.fuel_pos.tobytes()


# --------------------------------------------------------------------------------------
# Fire-rate limiting
# --------------------------------------------------------------------------------------


def test_launch_cadence_comes_from_the_mechanism_not_the_config_ceiling():
    """Throughput must be set by the queue pitch and the flywheel's recovery from each
    ball's 12.7% dip, NOT by shooting.fire_rate. The ceiling is a loop guard; if lowering it
    changes the cadence a driver sees, the sim is limiting the robot by fiat."""
    def cadence(fire_rate: float) -> int:
        sim = Sim(
            _blue_cfg(
                shooting=ShootingConfig(fire_rate=fire_rate),
                mechanism=MechanismConfig(path_capacity=8, transit_time=0.1),
            )
        )
        s = sim.reset(0)
        sim.start_match()
        for _ in range(6):  # let the first ball finish transit
            s = sim.step(Controls.zeros(1))
        mid = int(s.robot_hopper[0])
        for _ in range(50):
            s = sim.step(Controls.zeros(1))
        return mid - int(s.robot_hopper[0])

    default = cadence(ShootingConfig().fire_rate)
    assert 4 <= default <= 8, f"mechanism cadence off: {default} launches in 1 s"
    assert cadence(50.0) == default, "the default ceiling is still binding the cadence"


# --------------------------------------------------------------------------------------
# B2: pre-match auto-fire scores nothing
# --------------------------------------------------------------------------------------


def test_prematch_autofire_scores_nothing():
    """B2: a practice-mode robot auto-firing in PRE_MATCH (match never started) accrues NO
    score — the flight + recirculation visuals still run, but ScoreState stays zero."""
    sim = Sim(_blue_cfg(mechanism=MechanismConfig(transit_time=0.2)))  # practice_mode default.
    sim.reset(0)
    for _ in range(200):
        sim.step(Controls.zeros(1))  # never start_match().
    assert not sim.match_running
    blue = sim._fsm.score.scores[Alliance.BLUE]
    assert blue.auto_fuel == 0 and blue.teleop_fuel == 0
    from pwrdrive.core.match import EventType

    scored = [
        e for e in sim._fsm.events if e.type in (EventType.FUEL_SCORED, EventType.FUEL_MISSED)
    ]
    assert scored == []


# --------------------------------------------------------------------------------------
# M2: G403 AUTO center-line auto-foul (unchanged)
# --------------------------------------------------------------------------------------


def _g403_cfg(start_pose):
    return Config(
        seed=0,
        robots=(
            RobotEntry(name="b0", alliance="blue", control="scripted", start_pose=start_pose),
            RobotEntry(name="r0", alliance="red", control="idle", start_pose=(15.0, 1.0, 3.14)),
        ),
        match=MatchConfig(practice_mode=False),
    )


def _count_g403(sim):
    from pwrdrive.core.match import EventType

    return sum(1 for e in sim.last_events if getattr(e, "type", None) is EventType.G403_FOUL)


def test_g403_fully_across_center_in_auto_fouls_once():
    sim = Sim(_g403_cfg((7.0, 4.0345, 0.0)))
    sim.reset(0)
    c = Controls.zeros(2)
    c.chassis[0, 0] = 3.5
    total = 0
    for _ in range(300):
        sim.step(c)
        total += _count_g403(sim)
        if sim._fsm.state.name != "AUTO":
            break
    assert total == 1, f"expected exactly one G403 foul, got {total}"
    assert sim._fsm.score.scores[Alliance.RED].foul_points == 15
    assert sim._fsm.score.scores[Alliance.BLUE].foul_points == 0


def test_g403_partial_center_overlap_no_foul():
    sim = Sim(_g403_cfg((8.2705, 4.0345, 0.0)))
    sim.reset(0)
    c = Controls.zeros(2)
    total = 0
    for _ in range(100):
        sim.step(c)
        total += _count_g403(sim)
    assert total == 0
    assert sim._fsm.score.scores[Alliance.RED].foul_points == 0


# --------------------------------------------------------------------------------------
# M5: spawn validation at reset() (unchanged)
# --------------------------------------------------------------------------------------


def test_spawn_validation_trench_overlap_raises():
    from pwrdrive.config.models import ConfigError

    cfg = Config(
        seed=0,
        robots=(
            RobotEntry(
                name="b0", alliance="blue", control="idle", start_pose=(4.0284, 1.5703, 0.0)
            ),
        ),
    )
    try:
        Sim(cfg).reset(0)
    except ConfigError as e:
        assert "b0" in str(e) and "trench" in str(e)
    else:
        raise AssertionError("expected ConfigError for a trench-overlap start pose")


def test_spawn_validation_legal_pose_ok():
    sim = Sim(_blue_cfg(start_pose=(2.0, 4.0, 0.0)))
    sim.reset(0)
    assert sim.state().tick == 0


# --------------------------------------------------------------------------------------
# Default auton (auton_shoot) — mechanism rebuild deliverable 6
# --------------------------------------------------------------------------------------


def _auton_battleroom_cfg(seed=0):
    return Config(
        seed=seed,
        match=MatchConfig(practice_mode=False),
        robots=(
            RobotEntry(
                name="red0", alliance="red", control="human", start_pose=(14.141, 1.3, 3.14159)
            ),
            RobotEntry(
                name="red1",
                alliance="red",
                control="scripted",
                start_pose=(14.141, 4.0345, 3.14159),
            ),
            RobotEntry(name="blue0", alliance="blue", control="human", start_pose=(2.4, 1.3, 0.0)),
            RobotEntry(
                name="blue1", alliance="blue", control="scripted", start_pose=(2.4, 4.0345, 0.0)
            ),
        ),
    )


def _run_auton(sim, cfg, ticks):
    from pwrdrive.app.cli import _build_auton_sources, _build_sources, _controls_from_sources

    sources = _build_sources(cfg, keyboard=None)
    auton_sources = _build_auton_sources(cfg)
    s = sim.state()
    for _ in range(ticks):
        c = _controls_from_sources(sources, s, cfg.num_robots, auton_sources)
        s = sim.step(c)
    return s


def test_default_auton_scores_auto_fuel_across_seeds():
    """The default auton auto-fires its preloads then collects + returns to score more — a
    healthy AUTO fuel total each side, in every match across seeds (no shoot control)."""
    for seed in range(5):
        cfg = _auton_battleroom_cfg(seed)
        sim = Sim(cfg)
        sim.reset(seed)
        s = _run_auton(sim, cfg, 1050)
        assert int(s.match.auto_fuel[0]) >= 3, f"RED low AUTO fuel at seed {seed}"
        assert int(s.match.auto_fuel[1]) >= 3, f"BLUE low AUTO fuel at seed {seed}"


def test_default_auton_drives_during_auto():
    """Adam wants autons to visibly DRIVE during AUTO: after firing its preloads a scripted
    auton robot leaves its start line to collect from the near pile, then returns."""
    cfg = _auton_battleroom_cfg(seed=0)
    sim = Sim(cfg)
    s = sim.reset(0)
    from pwrdrive.app.cli import _build_auton_sources, _build_sources, _controls_from_sources

    sources = _build_sources(cfg, keyboard=None)
    auton_sources = _build_auton_sources(cfg)
    # Track the scripted blue robot (index 3): its x should move meaningfully during AUTO as
    # it drives out to collect after the preloads fire.
    x0 = float(s.robot_pose[3, 0])
    max_dx = 0.0
    for _ in range(1000):  # through AUTO.
        c = _controls_from_sources(sources, s, cfg.num_robots, auton_sources)
        s = sim.step(c)
        max_dx = max(max_dx, abs(float(s.robot_pose[3, 0]) - x0))
    assert max_dx > 0.5, "auton did not visibly drive to collect during AUTO"


def test_default_auton_never_violates_g403():
    """The default auton stays a safe margin short of the center line while collecting, so it
    triggers no G403 AUTO center-line foul (either alliance)."""
    from pwrdrive.core.match import EventType

    cfg = _auton_battleroom_cfg(seed=0)
    sim = Sim(cfg)
    sim.reset(0)
    from pwrdrive.app.cli import _build_auton_sources, _build_sources, _controls_from_sources

    sources = _build_sources(cfg, keyboard=None)
    auton_sources = _build_auton_sources(cfg)
    s = sim.state()
    g403 = 0
    while int(s.match.match_state) in (0, 1):  # PRE/AUTO only.
        c = _controls_from_sources(sources, s, cfg.num_robots, auton_sources)
        s = sim.step(c)
        g403 += sum(1 for e in sim.last_events if getattr(e, "type", None) is EventType.G403_FOUL)
        if s.tick > 1100:
            break
    assert g403 == 0
    assert sim._fsm.score.scores[Alliance.RED].foul_points == 0
    assert sim._fsm.score.scores[Alliance.BLUE].foul_points == 0


def test_idle_auton_opt_out_scores_nothing():
    """A robot with auton = "idle" does not fire in AUTO — it stands still and scores no AUTO
    fuel (opt-out works end-to-end)."""
    from pwrdrive.app.cli import _build_auton_sources, _build_sources, _controls_from_sources

    cfg = Config(
        seed=0,
        match=MatchConfig(practice_mode=False),
        robots=(
            RobotEntry(
                name="b0", alliance="blue", control="human", auton="idle",
                start_pose=(2.4, 4.0345, 0.0),
            ),
        ),
    )
    sim = Sim(cfg)
    s = sim.reset(0)
    sources = _build_sources(cfg, keyboard=None)
    auton_sources = _build_auton_sources(cfg)
    x0 = float(s.robot_pose[0, 0])
    for _ in range(1000):
        c = _controls_from_sources(sources, s, cfg.num_robots, auton_sources)
        s = sim.step(c)
    assert int(s.match.auto_fuel[1]) == 0
    assert int(s.robot_hopper[0]) == sim.config.effective_preload  # preloads untouched (idle).
    assert abs(float(s.robot_pose[0, 0]) - x0) < 0.05


def test_auton_is_deterministic_pure_function_of_state():
    """The auton is a pure function of the observed state (no RNG): two identical auton
    sessions produce a bit-identical qpos/qvel trajectory + identical AUTO fuel."""
    def run():
        cfg = _auton_battleroom_cfg(seed=7)
        sim = Sim(cfg)
        sim.reset(7)
        s = _run_auton(sim, cfg, 700)
        return sim._data.qpos.tobytes() + sim._data.qvel.tobytes(), int(s.match.auto_fuel[1])

    a_bytes, a_fuel = run()
    b_bytes, b_fuel = run()
    assert a_bytes == b_bytes
    assert a_fuel == b_fuel


# --------------------------------------------------------------------------------------
# Schema V4 fixed-width + recording round-trip
# --------------------------------------------------------------------------------------


def test_schema_v7_and_fixed_width():
    """State reports STATE_SCHEMA_V7, carries robot_intake_impacts (N,), the intake-damage
    fields, the shooter block and the path block, and the match block stays fixed-width
    across phases."""
    sim = Sim(_blue_cfg())
    s0 = sim.reset(0)
    assert s0.schema == STATE_SCHEMA_V7
    assert s0.robot_intake_impacts.shape == (1,)
    assert s0.robot_intake_impacts.dtype == np.int32
    assert s0.robot_path_jammed.shape == s0.robot_shot_exit.shape == s0.robot_feed_dry.shape == (1,)
    m0 = s0.match
    shapes0 = _match_shapes(m0)
    sim.start_match()
    for _ in range(1600):
        s = sim.step(Controls.zeros(1))
    assert _match_shapes(s.match) == shapes0
    assert s.robot_intake_impacts.shape == (1,)


def _match_shapes(m):
    return (
        m.hub_status.shape,
        m.hub_active.shape,
        m.match_points.shape,
        m.auto_fuel.shape,
        m.rp_flags.shape,
    )


def test_state_copy_deep_copies_impacts():
    """State.copy() deep-copies robot_intake_impacts (recording safety)."""
    sim = Sim(_blue_cfg())
    s = sim.reset(0)
    c = s.copy()
    c.robot_intake_impacts[0] = 999
    assert s.robot_intake_impacts[0] != 999


def test_recording_round_trip_v7(tmp_path):
    """A recorded session round-trips through the writer/reader at STATE_SCHEMA_V7:
    robot_intake_impacts and the new event kinds (MISSED / INTAKE_IMPACT) survive, and the
    reconstructed State matches the recorded State bit-for-bit on the new field."""
    from pwrdrive.record.reader import SessionReader
    from pwrdrive.record.writer import ParquetRecorder

    cfg = Config(
        seed=3,
        match=MatchConfig(practice_mode=False),
        robots=(
            RobotEntry(name="b0", alliance="blue", control="idle", start_pose=(2.0, 4.0, 0.0)),
            RobotEntry(name="r0", alliance="red", control="idle", start_pose=(4.5, 4.0, 0.0)),
        ),
    )
    path = tmp_path / "s.parquet"
    sim = Sim(cfg)
    s = sim.reset(3)
    rec = ParquetRecorder(cfg, path, batch_rows=32)
    recorded_impacts: list[bytes] = []
    for t in range(120):
        c = Controls.zeros(2)
        c.chassis[0] = [3.5, 0.0, 0.0]
        c.intake_active[0] = True
        s = sim.step(c)
        rec.record(t, s, c, sim.last_events)
        recorded_impacts.append(s.robot_intake_impacts.tobytes())
    rec.close()

    reader = SessionReader(path)
    assert reader.header.state_schema == "STATE_SCHEMA_V7"
    for t in range(reader.num_ticks):
        st = reader.state_at(t)
        assert st.robot_intake_impacts.tobytes() == recorded_impacts[t]
    kinds = {e.kind for e in reader.events}
    assert "INTAKE_IMPACT" in kinds, "INTAKE_IMPACT events must survive the round-trip"


# --------------------------------------------------------------------------------------
# Washing-machine loop (cold-start review, deliverable 5)
# --------------------------------------------------------------------------------------


def test_an_out_of_zone_ball_leaves_and_does_not_come_straight_back():
    """The washing-machine check. An out-of-zone robot with the intake running used to
    dribble its ball onto the carpet in front of its own mouth and re-eat it forever. It now
    LAUNCHES the ball, so the ball leaves the robot entirely: one CAPTURE, one FIRED, and
    the ball is nowhere near the intake afterwards."""
    import mujoco

    cfg = Config(
        seed=1,
        match=MatchConfig(practice_mode=False),  # match running -> auto-fire attempts fire.
        fuel=FuelConfig(pool_size=3, depot_count=0, chute_count=0, preload=0),
        # x=8 is the neutral zone (outside both alliance zones) -> every auto-fire is invalid
        # (G407) -> a launch that does not count. Idle control so only our injected intake
        # flag drives the mechanism.
        robots=(
            RobotEntry(name="b0", alliance="blue", control="idle", start_pose=(8.0, 4.0345, 0.0)),
        ),
        mechanism=MechanismConfig(recapture_cooldown_s=1.5),
    )
    sim = Sim(cfg)
    sim.reset(1)
    # Drop a ball into the intake mouth (robot-frame capture_center x=0.58 ahead of body).
    ball = 0
    q = sim._fuel.qpos_slice(ball)  # noqa: SLF001
    sim._data.qpos[q.start : q.start + 3] = [8.58, 4.0345, 0.075]  # noqa: SLF001
    mujoco.mj_forward(sim._model, sim._data)  # noqa: SLF001

    c = Controls.zeros(1)
    c.intake_active[0] = True
    caps = 0
    dribs = 0
    # Track per-100-tick (2 s) windows so we assert "within ANY 2 s window".
    window_caps: list[int] = []
    window_dribs: list[int] = []
    peak_z = 0.0
    for t in range(300):  # 6 s
        sim.step(c)
        peak_z = max(peak_z, float(sim._fuel.positions(sim._data)[ball][2]))  # noqa: SLF001
        for e in sim.last_events:
            k = getattr(e, "kind", None)
            if k == "CAPTURE":
                caps += 1
                window_caps.append(t)
            if k == ShotResult.FIRED.value:
                dribs += 1
                window_dribs.append(t)

    # Exactly one capture + one dribble for this ball over the whole run (no loop).
    assert caps == 1, f"expected 1 CAPTURE (washing-machine loop gives many); got {caps}"
    assert dribs == 1, f"expected 1 launch (washing-machine loop gives many); got {dribs}"

    # And it holds within any 2 s (100-tick) window (a loop would cluster many per window).
    def _max_in_window(ticks: list[int], w: int = 100) -> int:
        if not ticks:
            return 0
        return max(sum(1 for u in ticks if lo <= u < lo + w) for lo in range(0, 300, 10))

    assert _max_in_window(window_caps) <= 1
    assert _max_in_window(window_dribs) <= 1

    # It left on an arc that cleared the hub opening height — thrown, not spat back out in
    # front of the mouth where the still-running intake would eat it again.
    assert peak_z > 1.83, f"the ball only ever reached {peak_z:.2f} m — it did not fly"


# --------------------------------------------------------------------------------------
# B1: preloads are STAGED in PRE_MATCH (cold-start review)
# --------------------------------------------------------------------------------------


def test_preloads_do_not_self_fire_in_pre_match():
    """B1: preloads are STAGED (held at rest) in PRE_MATCH — they must NOT self-fire before
    the match. At match start they begin transit and fire under the AUTO banner, scoring as
    AUTO fuel. A driver running the intake in PRE_MATCH un-stages them (practice is practice).
    """
    # Blue robot on its starting line (in-zone) so a match-start volley scores.
    cfg = _blue_cfg(start_pose=(2.4, 4.0345, 0.0))
    sim = Sim(cfg)
    s = sim.reset(0)
    n_pre = int(s.robot_hopper[0])
    assert n_pre == sim.config.effective_preload > 0, "no preloads staged"

    # 10 s of PRE_MATCH with NO input: the path must be untouched (no self-fire).
    for _ in range(500):
        s = sim.step(Controls.zeros(1))
    assert int(s.robot_hopper[0]) == n_pre, "preloads self-fired in PRE_MATCH (B1)"
    assert int(s.match.match_state) == 0  # still PRE_MATCH.
    assert int(s.match.auto_fuel[1]) == 0  # blue scored nothing pre-match.

    # Start the match: preloads begin transit and fire under AUTO, scoring as AUTO fuel.
    sim.start_match()
    for _ in range(400):
        s = sim.step(Controls.zeros(1))
        if int(s.match.match_state) != 1:  # left AUTO.
            break
    assert int(s.robot_hopper[0]) == 0, "staged preloads never fired after match start"
    assert int(s.match.auto_fuel[1]) == n_pre, "preloads did not score as AUTO fuel"


def test_pre_match_intake_unstages_preloads():
    """B1: running the intake in PRE_MATCH un-stages the preloads into normal transit
    (practice is practice) — the mechanism feeds + fires so a driver can test it pre-match,
    while it still scores nothing (match not running)."""
    cfg = _blue_cfg(start_pose=(2.4, 4.0345, 0.0))
    sim = Sim(cfg)
    s = sim.reset(0)
    assert sim._intake.has_staged()  # noqa: SLF001

    c = Controls.zeros(1)
    c.intake_active[0] = True  # driver runs the intake in PRE_MATCH.
    fired = False
    for _ in range(120):
        s = sim.step(c)
        if any(getattr(e, "kind", None) == ShotResult.FIRED.value for e in sim.last_events):
            fired = True
    assert not sim._intake.has_staged()  # noqa: SLF001 — un-staged by the practice intake.
    assert fired, "pre-match practice intake did not feed/fire the mechanism"
    assert int(s.match.match_state) == 0  # still PRE_MATCH.
    assert int(s.match.auto_fuel[1]) == 0  # practice scores nothing.


def test_r_reset_restages_preloads():
    """B1: R reset (sim.reset) re-stages the preloads, so every session and every reset
    starts with a full, held path (not an empty one from a prior self-fire)."""
    cfg = _blue_cfg(start_pose=(2.4, 4.0345, 0.0))
    sim = Sim(cfg)
    sim.reset(0)
    sim.start_match()
    for _ in range(400):
        s = sim.step(Controls.zeros(1))
        if int(s.robot_hopper[0]) == 0:
            break
    # Reset re-stages.
    s = sim.reset(0)
    assert int(s.robot_hopper[0]) == sim.config.effective_preload
    assert sim._intake.has_staged()  # noqa: SLF001


def test_spawn_validation_sees_the_deployed_intake():
    """The intake collider reaches 0.636 m from the robot centre against the bumper's
    0.457 m, so a pose can clear the bumper check and still bury the deployed roller in a
    trench leg -- which reset then "fixed" by shoving the robot off its authored pose.
    x=3.70 at y=6.65 sinks the bumper only 0.128 m into trench_blue_high_leg_lo (inside the
    0.15 m typo tolerance) but the roller 0.307 m."""
    from pwrdrive.config.models import ConfigError

    cfg = Config(
        seed=0,
        robots=(
            RobotEntry(name="b0", alliance="blue", control="idle", start_pose=(3.70, 6.65, 0.0)),
        ),
    )
    try:
        Sim(cfg).reset(0)
    except ConfigError as e:
        assert "b0" in str(e) and "deployed intake" in str(e) and "trench" in str(e)
    else:
        raise AssertionError("expected ConfigError for a buried-intake start pose")

    # 0.10 m further back the roller only grazes the leg; still a legal spawn.
    Sim(cfg.model_copy(update={"robots": (
        RobotEntry(name="b0", alliance="blue", control="idle", start_pose=(3.50, 6.65, 0.0)),
    )})).reset(0)


# --------------------------------------------------------------------------------------
# Ledger PHY-33, GAME-19, GAME-23, GAME-28
# --------------------------------------------------------------------------------------


def _only_preloads(preload=3):
    return FuelConfig(pool_size=8, depot_count=0, chute_count=0, preload=preload)


def _start(*robots, **config):
    """Reset a Sim with robots ``(name, alliance, start_pose)``. -> (sim, zone warnings)."""
    cfg = Config(
        fuel=_only_preloads(0),
        robots=tuple(
            RobotEntry(name=n, alliance=a, control="idle", start_pose=p) for n, a, p in robots
        ),
        **config,
    )
    sim = Sim(cfg)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sim.reset(0)
    return sim, [str(w.message) for w in caught if "ALLIANCE ZONE" in str(w.message)]


@pytest.mark.build("box")
def test_spawn_validation_robot_on_robot_raises_and_out_of_zone_warns():
    from pwrdrive.config.models import ConfigError

    # Bumpers are 0.914 m square, 1.293 m across when turned by 45 degrees. An overlap counts
    # from 0.15 m: these are 0.17 m, or 0.20 m for the turned one.
    ann = ("ann", "blue", (2.0, 4.0, 0.0))
    for pose in ((2.74, 4.0, 0.0), (1.26, 4.0, 0.0), (2.0, 4.74, 0.0), (2.9, 4.0, np.pi / 4)):
        with pytest.raises(ConfigError, match="'ann' .* overlaps robot 'bob'"):
            _start(ann, ("bob", "red", pose))
    with pytest.raises(ConfigError, match="'bob' .* overlaps robot 'cat'"):
        _start(
            ("ann", "blue", (2.0, 1.5, 0.0)),
            ("bob", "blue", (2.0, 4.0, 0.0)),
            ("cat", "blue", (2.5, 4.3, 0.0)),
        )
    assert _start(ann, ("bob", "blue", (2.8, 4.0, 0.0)))[1] == [], "0.11 m is a graze"
    for x, y in ((2.0, 5.2), (3.3, 4.0)):
        sim, said = _start(ann, ("bob", "blue", (x, y, 0.0)))
        assert np.allclose(sim.state().robot_pose[:, :2], [(2.0, 4.0), (x, y)], atol=0.02)
        assert said == []

    # The blue zone ends at x = 4.003 and the red one starts at x = 12.538.
    for alliance, outside, just_outside, touching in (
        ("blue", (6.0, 4.0, 0.0), (4.50, 5.6, 0.0), (4.42, 5.6, 0.0)),
        ("red", (10.5, 4.0, 0.0), (12.04, 5.6, np.pi), (12.12, 5.6, np.pi)),
    ):
        sim, said = _start(("ann", alliance, outside))
        assert len(said) == 1
        assert "'ann'" in said[0] and f"outside its own {alliance} ALLIANCE ZONE" in said[0]
        c = Controls.zeros(1)
        c.chassis[0] = [0.0, 2.0, 0.0]
        for _ in range(50):
            s = sim.step(c)
        assert s.tick == 50 and s.robot_pose[0, 1] - outside[1] > 0.5, "the run did not go on"
        assert len(_start(("ann", alliance, just_outside))[1]) == 1
        assert _start(("ann", alliance, touching))[1] == []


@pytest.mark.build("box")
def test_spawn_validation_does_not_notice_a_robot_inside_a_field_wall():
    """Today's behaviour, not the wanted one: a wall is 0.10 m thick and an overlap counts from
    0.15 m, so no pose can trip the wall check. The settle then throws the robot out."""
    from pwrdrive.config.models import ConfigError

    for pose in ((0.3, 4.0, 0.0), (2.0, 0.3, 0.0)):
        try:
            sim, _ = _start(("ann", "blue", pose), field_file=OLD_FIELD)
        except ConfigError as e:
            pytest.fail(f"the gap is closed, so assert the refusal here instead: {e}")
        assert np.linalg.norm(sim.state().robot_pose[0, :2] - pose[:2]) > 1.0


@pytest.mark.build("box")
@pytest.mark.parametrize("yaw", [0.0, np.pi], ids=["hub_ahead", "hub_behind"])
def test_aim_gate_is_exactly_the_default_tolerance(yaw):
    """The turret speeds up by 3.4 rad/s within the tick that judges it, which is 0.068 rad, so the
    start error is chosen to leave the stated one. Facing away puts the target at the +-pi seam."""
    cfg = _blue_cfg(start_pose=(2.5, 4.0345, yaw)).model_copy(update={"fuel": _only_preloads()})
    sim = Sim(cfg)

    def feed(start_error: float) -> tuple[float, list[tuple]]:
        sim.reset(0)
        ball = sim.fuel.hoppers[0][0]
        sim.intake._path_state[ball] = PathState.READY
        shooter = sim._shooting.shooter
        shooter.turret[0] = _wrap(shooter.turret_target[0] - start_error)
        s = sim.step(Controls.zeros(1))
        assert bool(s.robot_spun_up[0]) or any(e.kind == "FIRED" for e in sim.last_events)
        shots = [e for e in sim.last_events if getattr(e, "kind", None) in ("FIRED", "HELD")]
        return float(s.robot_turret_err[0]), [(e.kind, *e.data[:1]) for e in shots]

    for sign in (1.0, -1.0):
        error, shots = feed(sign * 0.1470)
        assert error == pytest.approx(sign * 0.079, abs=5e-4)
        assert [kind for kind, _ in shots] == ["FIRED"]

        error, shots = feed(sign * 0.1490)
        assert error == pytest.approx(sign * 0.081, abs=5e-4)
        assert shots == [("HELD", "aim")]
        sim.step(Controls.zeros(1))
        assert "FIRED" in {getattr(e, "kind", None) for e in sim.last_events}, "still held on aim"


def _launches(alliance, x, policy, *, match=True):
    """Let a parked robot land its three preloads in its hub.
    -> [(launches so far, own points, opponent's points)] per tick, and the foul events."""
    cfg = Config(
        robots=(
            RobotEntry(
                name="a",
                alliance=alliance,
                control="idle",
                start_pose=(x, 4.0345, 0.0 if alliance == "blue" else np.pi),
            ),
        ),
        fuel=_only_preloads(),
        field_file=OLD_FIELD,  # it has no net, which stops these on the corrected field
        mechanism=MechanismConfig(jam_end_rate=0.0),
        shooting=ShootingConfig(policy=policy),
    )
    sim = Sim(cfg)
    sim.reset(0)
    if match:
        sim.start_match()
    c = Controls.zeros(1)
    c.intake_active[0] = not match
    own, opponent = (1, 0) if alliance == "blue" else (0, 1)
    fired, landed, rows, fouls = 0, 0, [], []
    for _ in range(200):
        s = sim.step(c)
        kinds = [getattr(e, "kind", None) for e in sim.last_events]
        fired += kinds.count("FIRED")
        landed += kinds.count("ARRIVAL")
        fouls += [e.data for e in sim.last_events if getattr(e, "kind", None) == "FOUL_G407"]
        points = s.match.match_points
        rows.append((fired, int(points[own]), int(points[opponent])))
    assert fired == landed == 3, "the scenario needs three launches that reach the hub"
    return rows, fouls


@pytest.mark.build("box")
@pytest.mark.parametrize(
    "alliance, opponent, x_out, x_in", [("blue", "R", 6.8, 2.5), ("red", "B", 9.7, 14.0)]
)
def test_g407_miss_eject_foul_adds_15_points_to_the_opponent(alliance, opponent, x_out, x_in):
    rows, fouls = _launches(alliance, x_out, ShotPolicy.MISS_EJECT)
    assert all(theirs == 15 * fired for fired, _, theirs in rows)
    assert rows[-1] == (3, 0, 45), "three fouled launches, none of which may score"
    assert fouls == [(opponent, 15)] * 3

    rows, fouls = _launches(alliance, x_out, ShotPolicy.REFUSE)
    assert rows[-1] == (3, 0, 0) and fouls == []
    rows, fouls = _launches(alliance, x_in, ShotPolicy.MISS_EJECT)
    assert rows[-1] == (3, 3, 0) and fouls == []
    rows, fouls = _launches(alliance, x_out, ShotPolicy.MISS_EJECT, match=False)
    assert rows[-1] == (3, 0, 0) and fouls == []


def _volley(press_m: str):
    """Shoot three preloads at the own hub, unstaged by running the intake. M is pressed
    "before" the first tick, "in_flight" just after the first launch, or "never".
    -> launch ticks, arrivals (tick, scored, BLUE fuel points so far), M tick, sim."""
    cfg = _blue_cfg((2.2, 4.0, 0.0), mechanism=MechanismConfig(jam_end_rate=0.0)).model_copy(
        update={"fuel": _only_preloads()}
    )
    sim = Sim(cfg)
    sim.reset(0)
    c = Controls.zeros(1)
    c.intake_active[0] = True
    launches, arrivals, m_tick = [], [], None
    for t in range(200):
        if m_tick is None and (press_m == "before" or (press_m == "in_flight" and launches)):
            sim.start_match()
            m_tick = t
        s = sim.step(c)
        for e in sim.last_events:
            if getattr(e, "kind", None) == "FIRED":
                assert e.data[2], "this shot misses the hub, so it proves nothing"
                launches.append(t)
            elif getattr(e, "kind", None) == "ARRIVAL":
                arrivals.append((t, e.data[2], int(s.match.match_points[1])))
    assert len(launches) == len(arrivals) == 3
    return launches, arrivals, m_tick, sim


@pytest.mark.build("box")
def test_prematch_shot_that_lands_on_target_scores_nothing():
    from pwrdrive.core.match import EventType

    in_play, scored_in_play, _, _ = _volley("before")
    assert [(ok, points) for _, ok, points in scored_in_play] == [(True, 1), (True, 2), (True, 3)]

    launches, arrivals, _, sim = _volley("never")
    assert launches == in_play, "the pre-match shots are the ones that score in play"
    assert [t for t, _, _ in arrivals] == [t for t, _, _ in scored_in_play]
    assert [(ok, points) for _, ok, points in arrivals] == [(False, 0)] * 3
    match = sim.state().match
    assert not match.running
    for tally in (match.match_points, match.auto_fuel, match.teleop_fuel):
        assert tally.tolist() == [0, 0]
    assert not any(e.type in (EventType.FUEL_SCORED, EventType.FUEL_MISSED) for e in sim.fsm.events)

    launches, arrivals, m_tick, sim = _volley("in_flight")
    assert launches[0] < m_tick < min(arrivals[0][0], launches[1])
    assert [(ok, points) for _, ok, points in arrivals] == [(False, 0), (True, 1), (True, 2)]
    assert sim.state().match.auto_fuel.tolist() == [0, 2]
