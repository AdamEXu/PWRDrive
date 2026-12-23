"""Drive-feel acceptance (DESIGN §3.5).

Adam's complaint that started this file: "it's like there's 0 friction... the robot doesn't
keep rolling [i.e. it SHOULD stop]" and "you can keep going at a certain velocity into a
wall sort of when deaccelerating into a wall".

Both were originally fixed inside the command envelope — an asymmetric accel/decel slew
plus an anti-windup clamp on the commanded-velocity integrator. Under
drive_model="module" neither mechanism exists any more: the command is clamped and handed
straight to the drive torque law (drivetrain._command_clamp / _drive_force), exactly as
2026Rebuilt does, and the feel is an OUTCOME of the motor. So the tests here no longer
assert envelope constants; they assert quantities derivable from the motor, the battery and
the traction cap. The behaviours themselves are unchanged and still enforced: a release
brakes with the wheels biting, a stalled robot goes dead the moment the stick is released,
and a held shove stays firm.

Scenario lanes (assets/field/rebuilt_2026.toml): the y=6.5 band reaches the red
alliance wall (x=16.541) clear of the outpost (y<1.54), depot (y~2.2-2.9) and tower
(y~3.5-4.6). y=5.7 is clear only as far as x~4.0 -- it then runs over bump_blue_high
(center y=5.669, y-span 4.55-6.79) and the robot goes airborne, which costs it all drive
authority for the duration. The long runway is y=7.5, through the trench clear opening
(y 6.70-8.07): measured zero airborne substeps over the full field length.
scripts/feel_check.py prints these numbers (and PNG strips) for by-hand tuning.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pwrdrive.config.models import Config, FuelConfig, MatchConfig, RobotEntry, RobotParams
from pwrdrive.core.sim import WRIST_CMD_BOTTOM, Controls, Sim
from tests.torque_law_ref import time_to_speed

TICK = 0.02  # 50 Hz control tick
_MINIMAL_FUEL = FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0)


def _sim(start_pose: tuple[float, float, float]) -> Sim:
    cfg = Config(
        seed=0,
        match=MatchConfig(practice_mode=True),
        fuel=_MINIMAL_FUEL,
        robots=(RobotEntry(name="r0", start_pose=start_pose),),
    )
    sim = Sim(cfg)
    sim.reset(0)
    return sim


def _probe_planar_force(sim: Sim) -> np.ndarray:
    """Planar force (N) the drivetrain tracker would apply right now for the last
    effective command. Side-effect-free white-box probe (same pattern as
    test_pushing.test_idle_drivetrain_actually_applies_force): snapshots/restores the
    drivetrain state and clears xfrc afterwards."""
    dt = sim._drivetrain  # noqa: SLF001
    saved = dt.snapshot()
    dt.apply_substep(sim._data, sim._last_controls, sim._dt)  # noqa: SLF001
    f = sim._data.xfrc_applied[sim._body_ids[0], :2].copy()  # noqa: SLF001
    dt.restore(saved)
    sim._data.xfrc_applied[:] = 0.0  # noqa: SLF001
    return f


def _record_substep_forces(sim: Sim):
    """Wrap the drivetrain's per-substep force application and return
    ``(forces, first_of_tick)``: the planar force actually written to xfrc_applied at every
    SUBSTEP, and a flag for whether that substep opened a new control tick.

    Per-TICK sampling cannot see the failure this exists for. The drive0 setpoint is held
    for a whole tick, so anything that moves the force between two substeps of one tick is
    the plant oscillating against itself, and a 250 Hz alternation is invisible to a probe
    that only reads the last substep of each tick."""
    dt = sim._drivetrain  # noqa: SLF001
    bid = sim._body_ids[0]  # noqa: SLF001
    forces: list[np.ndarray] = []
    new_tick: list[bool] = []
    orig = dt.apply_substep

    def hook(data, controls, tick_dt):
        orig(data, controls, tick_dt)
        forces.append(data.xfrc_applied[bid, :2].copy())
        new_tick.append(dt._substep_i == 1)  # noqa: SLF001

    dt.apply_substep = hook
    return forces, new_tick


def test_release_stop_bites():
    """Full-speed key release stops like a swerve with wheels biting (pre-fix: 1.83 m /
    1.02 s of coasting)."""
    # x = 5.3 overlapped bump_blue_low_ramp_hi (x 4.660-5.299) AND trench_blue_low's CAD
    # leg (y 1.277-1.583), so Sim.reset ejected the robot before the first step and the
    # measurement ran wherever it landed. 6.6 is clear of both for the whole +y run.
    sim = _sim((6.6, 1.0, 0.0))
    c = Controls.zeros(1)
    c.chassis[0] = [0.0, 3.5, 0.0]
    s = sim.state()
    # 60 -> 80 ticks: the torque law reaches 3.5 m/s at ~tick 58 rather than ~tick 31, so 60
    # left no margin. The stop measurement itself is unchanged.
    for _ in range(80):
        s = sim.step(c)
    assert float(np.linalg.norm(s.robot_vel[0, :2])) > 3.4, "never reached cruise"
    rel_pos = s.robot_pose[0, :2].copy()

    c.chassis[0] = [0.0, 0.0, 0.0]
    stop_t = stop_d = None
    for t in range(60):
        s = sim.step(c)
        if float(np.linalg.norm(s.robot_vel[0, :2])) < 0.05:
            stop_t = (t + 1) * TICK
            stop_d = float(np.linalg.norm(s.robot_pose[0, :2] - rel_pos))
            break
    assert stop_t is not None, "robot never stopped after release (coasting)"
    assert stop_t <= 0.60, f"release-stop took {stop_t:.2f} s (floaty; want <= 0.60)"
    # Bounds now follow the torque law's own braking ceiling. Regen is stator-limited at
    # every speed (Phoenix's supply limit caps battery draw, not regen), so braking runs at
    # 4*eta*kT*G/r*I_stat/m = 9.51 m/s^2: 3.5^2/(2*9.51) = 0.64 m, plus the command latency
    # and the 20 ms setpoint hold. The window is unchanged from the max_decel=8.1 era
    # because the two numbers happen to land in the same place.
    assert 0.5 <= stop_d <= 1.0, f"release-stop distance {stop_d:.2f} m (want 0.5-1.0)"


def test_launch_rides_the_torque_law_not_an_accel_envelope():
    """0 -> 3.4 m/s matches the quasi-static integral of the law's own a(v), to one tick.

    This test used to pin 0.55-0.80 s against ``max_accel = 6.2``, an OUTCOME statistic
    measured off hardware. Under the torque law that constant has no reader: acceleration
    is an outcome here too, and it DROOPS, so a single constant cannot describe the launch.

    Two things changed with the battery increment, and both make the assertion tighter
    rather than looser. The predictor now solves the pack (``torque_law_ref``) instead of
    integrating a full-battery a_max(v): at 0.050 ohm the pack is 4*R_pack = 0.2 ohm of
    source impedance against the motor's own 0.033 ohm, so ignoring it is a 26% error in
    a(v), not the small conservative slack the old helper assumed. And the launch runs along
    +x, where the modules already point, instead of +y: the old +y run spent 0.22 s slewing
    the azimuth 90 degrees before it could accelerate, and the old bound's 0.35 s of slack
    was silently absorbing that. Azimuth cost is a real property with its own tests
    (test_module_azimuth); mixing it in here made this test unable to see a 25% modelling
    error in the thing it is named for.

    Honest comparison to hardware: the single clean full-throttle launch in
    2026-08-08_16-55-54 (t = 1676.96 s) goes 0.25 -> 3.40 m/s in 0.72 s, against 0.98 s
    here. The sim's first 140 ms are right and its droop is right; what it lacks is the real
    robot's mid-range recovery, which is one launch of evidence and cannot be identified
    from it. See the drive_supply_limit note in RobotParams.

    The predictor is told the pack load the sim actually carries through the launch, which
    is not zero: the wrist starts on its bottom hard stop and raises to MIDDLE at the 20 A
    smart limit, and it is still raising when the robot reaches 3.4 m/s. That is not a
    fudge and it is not circular -- the reference still solves the pack itself, from
    RobotParams alone; it just has to be describing the same robot. A predictor with no
    accessory term describes one whose intake and shooter are free."""
    rp = RobotParams()
    sim = _sim((1.2, 5.7, 0.0))
    c = Controls.zeros(1)
    c.chassis[0] = [3.5, 0.0, 0.0]
    t_34, amps = None, []
    for t in range(150):
        s = sim.step(c)
        amps.append(float(sim.power_state()[0][0]))
        if float(np.linalg.norm(s.robot_vel[0, :2])) >= 3.4:
            t_34 = (t + 1) * TICK
            break
    assert t_34 is not None, "never reached 3.4 m/s"
    predicted = time_to_speed(rp, 3.4, 3.5, accessory_a=float(np.mean(amps)))
    # One tick of command latency plus at most one of setpoint hold; nothing else is allowed.
    assert predicted <= t_34 <= predicted + 3 * TICK, (
        f"0->3.4 m/s in {t_34:.2f} s against the law's own quasi-static integral of "
        f"{predicted:.2f} s — the launch is not riding the torque law"
    )


def test_wall_release_goes_dead():
    """Ram the red alliance wall at full command, stall for ~1.6 s, release: the robot
    must go DEAD within 0.3 s — near-zero velocity AND near-zero residual drivetrain
    push (pre-fix: full 671 N shove sustained ~0.9 s after release)."""
    sim = _sim((14.6, 6.5, 0.0))
    c = Controls.zeros(1)
    c.chassis[0] = [3.5, 0.0, 0.0]
    s = sim.state()
    for _ in range(130):
        s = sim.step(c)
    # 15.75, not 16.03: the deployed intake collider reaches 0.636 m from robot centre,
    # so the roller — not the bumper — is what stalls against the wall.
    assert s.robot_pose[0, 0] > 15.75, "never reached the wall"
    assert abs(float(s.robot_vel[0, 0])) < 0.1, "not stalled against the wall"

    c.chassis[0] = [0.0, 0.0, 0.0]
    for _ in range(15):  # 0.3 s
        s = sim.step(c)
    speed = float(np.linalg.norm(s.robot_vel[0, :2]))
    force = float(np.linalg.norm(_probe_planar_force(sim)))
    assert speed < 0.05, f"still moving {speed:.3f} m/s 0.3 s after release at a wall"
    assert force < 30.0, f"residual wall push {force:.0f} N 0.3 s after release"
    # And it STAYS dead (no re-shove, no creep) over the next second.
    y0 = float(s.robot_pose[0, 1])
    for _ in range(50):
        s = sim.step(c)
    assert float(np.linalg.norm(s.robot_vel[0, :2])) < 0.02, "crept after settling"
    assert abs(float(s.robot_pose[0, 1]) - y0) < 0.02, "slid along the wall at rest"


def test_wall_push_held_saturates_the_motor_not_the_traction_cap():
    """Defense preserved, and now for a derivable reason: a HELD full-command shove into the
    wall saturates the DRIVE, and the drive's stall force is what the torque law says it is.

    Previously this asserted the shove reached 0.85 * mu*m*g = 570 N, which the old
    unbounded velocity tracker could always do. A real Kraken cannot: at zero rolling speed
    there is no back-EMF, so the module is limited by battery power, not by grip.
    Self-consistently, four modules each drawing drive_supply_limit pull the bus to
    V_oc - R_pack*4*I_supply and each delivers sqrt(I_supply*V_bus/R) of stator current —
    474 N total, comfortably UNDER the 671 N the carpet could hold. The physical content of
    this test is now that inequality: this robot's pushing is motor-limited, so mu never
    enters, and a defense policy cannot buy push by assuming grip it will never use.

    The wrist is pinned to BOTTOM because the predicted stall bus below is the drivetrain's
    alone. On AUTO the arm raises at the 20 A smart limit and the shove really is weaker for
    it -- that coupling is the subject of tests/test_power.py, not of this test."""
    sim = _sim((14.6, 6.5, 0.0))
    c = Controls.zeros(1)
    c.chassis[0] = [3.5, 0.0, 0.0]
    c.wrist_cmd[0] = WRIST_CMD_BOTTOM
    for _ in range(60):
        sim.step(c)
    forces = []
    for _ in range(75):  # 1.5 s of held stall shove
        sim.step(c)
        forces.append(float(_probe_planar_force(sim)[0]))

    rp = sim.config.robot_params
    kt_gr = rp.motor_kt * rp.drive_gear_ratio / rp.wheel_radius
    v_bus = rp.battery_v_oc - rp.battery_r_pack * 4.0 * rp.drive_supply_limit
    i_stall = min(
        rp.drive_stator_limit, math.sqrt(rp.drive_supply_limit * v_bus / rp.motor_resistance)
    )
    stall = 4.0 * rp.drive_efficiency * kt_gr * i_stall
    traction = rp.wheel_cof * rp.mass * 9.81
    assert stall < traction, "test premise gone: the motor now out-pushes the carpet"
    assert min(forces) > 0.95 * stall, (
        f"held wall shove sagged to {min(forces):.0f} N against a {stall:.0f} N motor stall"
    )
    assert max(forces) < 1.05 * stall, (
        f"held wall shove reached {max(forces):.0f} N, above the {stall:.0f} N the motor and "
        "the battery can deliver"
    )


def test_angled_wall_release_slide_is_damped():
    """Hit the wall at ~27° carrying 1.5 m/s of tangential speed, release at the stall:
    the slide along the frictionless (condim=1) wall shell must be braked out by the
    drivetrain (wheels biting) — dead within ~0.4 s and well under half a meter of drift,
    not a glide down the wall.

    Window widened 0.36 s -> 0.40 s in the cold-start review's anti-windup rework: the old
    symmetric ball-clamp pre-collapsed the stalled command onto the measured velocity, so a
    release started braking from an already-shrunk command. The new clamp only limits the
    command's LEAD over the measured velocity in its push direction (no teleport → no
    one-tick applied-force cliff, test_release_ramp_has_no_force_cliff), so on release the
    command ramps to zero on the max_decel envelope from the truthfully-tracked ~1.5 m/s
    tangential speed — the same clean brake, reaching < 0.05 m/s one tick (0.02 s) later."""
    sim = _sim((14.5, 5.2, 0.0))
    c = Controls.zeros(1)
    c.chassis[0] = [3.0, 1.5, 0.0]
    hit_tick = None
    s = sim.state()
    for _ in range(200):
        s = sim.step(c)
        if s.robot_pose[0, 0] > 15.85 and abs(float(s.robot_vel[0, 0])) < 0.3:
            hit_tick = True
            break
    assert hit_tick, "never stalled against the alliance wall"
    y_hit = float(s.robot_pose[0, 1])

    # Window 0.40 -> 0.46 s and drift 0.40 -> 0.42 m: braking is now the motor's own
    # stator-limited regen (9.51 m/s^2) rather than the hand-tuned max_decel=10.0, so
    # shedding the same ~1.5 m/s of tangential speed takes ~5% longer, plus a tick of
    # command latency and the 20 ms setpoint hold. Still a brake, not a glide (dead at
    # 0.44 s / 0.397 m).
    c.chassis[0] = [0.0, 0.0, 0.0]
    for _ in range(23):  # 0.46 s
        s = sim.step(c)
    assert abs(float(s.robot_vel[0, 1])) < 0.05, (
        f"still sliding along the wall at {s.robot_vel[0, 1]:+.2f} m/s after release"
    )
    assert abs(float(s.robot_pose[0, 1]) - y_hit) < 0.42, "slid too far along the wall"


def test_transitions_no_overshoot_or_rubber_banding():
    """Sprint -> strafe -> reverse-diagonal at full command: speed never exceeds the
    3.5 m/s envelope (no rubber-band overshoot), and the 90° strafe transition
    completes faster than the symmetric-envelope behavior (decel blending helps kill
    the old velocity component)."""
    # (5.3, 2.0) sits squarely inside `bump_blue_low_ramp_hi` (x 4.660-5.299,
    # y 1.283-3.517) under the regenerated field CAD — `Sim.reset` ejected the robot before
    # the first step and the three legs then ran from wherever it landed. (3.3, 0.8) is the
    # nearest start from which all three legs stay on carpet for their full 80 ticks.
    sim = _sim((3.3, 0.8, 0.0))
    c = Controls.zeros(1)
    legs = ((3.5, 0.0), (0.0, 3.5), (-2.4749, -2.4749))
    max_speed = 0.0
    strafe_settle = None
    for leg_i, (vx, vy) in enumerate(legs):
        c.chassis[0] = [vx, vy, 0.0]
        vhat = np.array([vx, vy]) / float(np.hypot(vx, vy))
        for t in range(80):
            s = sim.step(c)
            vel = s.robot_vel[0, :2]
            speed = float(np.linalg.norm(vel))
            max_speed = max(max_speed, speed)
            if (
                leg_i == 1
                and strafe_settle is None
                and speed > 3.1
                and float(vel @ vhat) > 0.9 * speed
            ):
                strafe_settle = (t + 1) * TICK
    assert max_speed <= 3.55, f"speed overshoot to {max_speed:.2f} m/s (rubber-banding)"
    # Bound 1.1 -> 1.25 s: a 90° transition must first BRAKE the old component at the
    # motor's 9.51 m/s^2 instead of the hand-tuned max_decel=10.0, and then SLEW the
    # azimuth 90 deg before the new component can be driven at all. The slew, not the
    # brake, is what the extra 0.15 s buys.
    assert strafe_settle is not None and strafe_settle <= 1.25, (
        f"90° strafe transition took {strafe_settle} s (mushy; symmetric envelope was ~1.2)"
    )


def test_release_braking_is_bounded_by_the_motor():
    """On release the command IS a step — 2026Rebuilt has no SlewRateLimiter — and the only
    thing that may bound the resulting braking is the motor.

    This test used to police the commanded-velocity integrator: it asserted the command
    could not move by more than ``max_decel * TICK`` in one tick, guarding an anti-windup
    clamp that could otherwise teleport it and produce a one-tick applied-force cliff. Under
    the torque law there is no commanded-velocity integrator at all (``_command_clamp``), so
    that failure mode cannot occur and the assertion has become a statement about a
    mechanism the sim no longer contains — asserting it would pin the double-count this
    increment removed.

    What survives, and is now derivable: braking is REGENERATIVE current through the same
    +-drive_stator_limit as motoring (Phoenix's supply limit caps battery draw, not regen),
    so the per-tick decel can never exceed the stator-limited ceiling, and the applied force
    can never exceed it either."""
    rp = RobotParams()
    kt_gr = rp.motor_kt * rp.drive_gear_ratio / rp.wheel_radius
    brake_ceiling = 4.0 * rp.drive_efficiency * kt_gr * rp.drive_stator_limit / rp.mass
    # Lane moved (5.8, 1.0) -> (2.0, 7.5) and the cruise phase 70 -> 130 ticks. The torque
    # law droops, so the robot needs ~1.3 s rather than ~0.9 s to reach cruise and then a
    # further ~1 s of clear carpet; the y=1.0 lane ends at the red colliders (x=11.319) and
    # the robot was arriving there mid-run, which reads as a 31.9 m/s^2 "force cliff" that
    # is really a crash. y=5.7 was NOT clear as its comment claimed -- it runs over
    # bump_blue_high (center y=5.669, y-span 4.55-6.79) and the robot is airborne with zero
    # drive authority for 65 of the run-up's 650 substeps. y=7.5 threads the trench clear
    # opening and is measured to run the full field length with none.
    sim = _sim((2.0, 7.5, 0.0))
    c = Controls.zeros(1)
    c.chassis[0] = [3.5, 0.0, 0.0]
    s = sim.state()
    for _ in range(130):
        s = sim.step(c)
    assert float(np.linalg.norm(s.robot_vel[0, :2])) > 3.4, "never reached cruise"

    c.chassis[0] = [0.0, 0.0, 0.0]
    prev_v = float(np.linalg.norm(s.robot_vel[0, :2]))
    max_force = 0.0
    max_decel = 0.0
    # 15 ticks of clean-carpet release (well clear of the far wall from this pose/heading).
    for _ in range(15):
        s = sim.step(c)
        v = float(np.linalg.norm(s.robot_vel[0, :2]))
        max_force = max(max_force, float(np.linalg.norm(_probe_planar_force(sim))))
        max_decel = max(max_decel, (prev_v - v) / TICK)
        prev_v = v
    assert max_decel <= 1.1 * brake_ceiling, (
        f"peak measured decel {max_decel:.1f} m/s2 exceeds the stator-limited braking "
        f"ceiling {brake_ceiling:.1f} - something outside the torque law is braking"
    )
    assert max_force <= 1.05 * brake_ceiling * rp.mass, (
        f"applied braking force {max_force:.0f} N exceeds "
        f"{brake_ceiling * rp.mass:.0f} N of stator-limited regen"
    )
    assert max_decel > 0.5 * brake_ceiling, (
        f"release only braked at {max_decel:.1f} m/s2 - the wheels are not biting"
    )


def _substep_force_steps(inject_bus_cycle: bool = False):
    """Launch to cruise and release on the y=7.5 trench lane, returning the per-substep
    applied-force steps split by whether the substep opened a new control tick, and by
    whether the step is measured on the force VECTOR or on its magnitude alone.

    The lane matters. y=5.7 runs straight over ``bump_blue_high`` (center y=5.669, y-span
    4.55-6.79) and the robot leaves the ground for 65 of 650 substeps, which is a real
    130 N force cliff and not a plant defect -- an airborne robot has no traction and
    correctly gets no force. y=7.5 threads the trench clear opening (y 6.70-8.07) and is
    the only lane measured to run the full field length with zero airborne substeps.

    ``inject_bus_cycle`` forces the pack voltage to alternate 8.62 <-> 14.60 V every
    substep, which is the 250 Hz limit cycle ``dynamics.swerve._torque_law`` describes.
    """
    sim = _sim((2.0, 7.5, 0.0))
    dt = sim._drivetrain  # noqa: SLF001
    if inject_bus_cycle:
        inner = dt.apply_substep
        parity = [0]

        def cycled(data, controls, tick_dt):
            dt._bank.vbus[:] = 8.62 if parity[0] % 2 else 14.60  # noqa: SLF001
            parity[0] += 1
            return inner(data, controls, tick_dt)

        dt.apply_substep = cycled

    forces, new_tick = _record_substep_forces(sim)
    c = Controls.zeros(1)
    c.chassis[0] = [3.5, 0.0, 0.0]
    s = sim.state()
    for _ in range(130):
        s = sim.step(c)
    if not inject_bus_cycle:
        assert float(np.linalg.norm(s.robot_vel[0, :2])) > 3.4, "never reached cruise"
    c.chassis[0] = [0.0, 0.0, 0.0]
    for _ in range(15):
        s = sim.step(c)

    f = np.asarray(forces)
    mag = np.linalg.norm(f, axis=1)
    vec_step = np.linalg.norm(np.diff(f, axis=0), axis=1)
    mag_step = np.abs(np.diff(mag))
    opens = np.asarray(new_tick[1:])
    return {
        "within_vec": vec_step[~opens],
        "within_mag": mag_step[~opens],
        "across_vec": vec_step[opens],
        "peak": float(mag.max()),
    }


def test_applied_force_is_continuous_between_substeps():
    """The applied drivetrain force may not jump between two substeps of ONE control tick
    by more than the plant can move in a substep.

    This restores the force-continuity bound that went out with
    ``test_release_ramp_has_no_force_cliff``. That bound (``max_df <= 320 N`` per tick) was
    dropped as a statement about the deleted commanded-velocity integrator, which it was;
    the assertion CLASS is not integrator-specific, and dropping it is what left the 250 Hz
    bus limit cycle to be found by hand instead (``drivetrain._drive_force``).

    The bound is re-derived for the torque law rather than carried over. Inside a tick the
    drive0 setpoint is HELD, so the applied force can only move for four reasons, and they
    separate cleanly into magnitude and direction:

        MAGNITUDE  4*fpa/R_m * [ (kP_w + kE_w)*a_max*h        chassis accel -> back-EMF
                               + alpha*R_pack*4*I_supply      pack relaxation, sag bounded
                                                              by the supply limit
                               + kI_w*max_vel*h ]             integrator      = 101 N
        DIRECTION  stall * (steer_rate_max + max_omega) * h    azimuth + yaw   =  30 N

    Both are asserted, because a defect that reverses the force at constant magnitude is
    invisible to the first and one that oscillates the magnitude is 30 N of slack away from
    hiding in the second. Measured on this lane: 16.1 N against the 101 N magnitude bound.

    The headroom is deliberate -- the bound is what the plant CAN do, not what it does --
    and the last assertion is what keeps it from being vacuous: the same bound must reject
    the historical 250 Hz bus cycle, and does, at 147 N."""
    rp = RobotParams()
    h = Config().solver.timestep
    circ = 2.0 * math.pi * rp.wheel_radius
    ke_w = rp.motor_ke * rp.drive_gear_ratio / rp.wheel_radius
    fpa = rp.drive_efficiency * rp.motor_kt * rp.drive_gear_ratio / rp.wheel_radius
    stall = 4.0 * fpa * rp.drive_stator_limit
    a_max = stall / rp.mass
    mag_bound = (
        4.0
        * fpa
        / rp.motor_resistance
        * (
            (rp.drive_kp / circ + ke_w) * a_max * h
            + (h / rp.battery_tau) * rp.battery_r_pack * 4.0 * rp.drive_supply_limit
            + (rp.drive_ki / circ) * rp.max_vel * h
        )
    )
    vec_bound = mag_bound + stall * (rp.steer_rate_max + rp.max_omega) * h

    r = _substep_force_steps()
    assert r["within_vec"].size > 400 and r["across_vec"].size > 100, "too few substeps"
    assert r["within_mag"].max() <= mag_bound, (
        f"applied force magnitude jumped {r['within_mag'].max():.0f} N between two substeps "
        f"of one tick, over the {mag_bound:.0f} N the plant can move at a held setpoint - "
        f"something in the loop is oscillating against itself"
    )
    assert r["within_vec"].max() <= vec_bound, (
        f"applied force vector jumped {r['within_vec'].max():.0f} N between two substeps of "
        f"one tick, over {vec_bound:.0f} N"
    )
    # Across a tick boundary the setpoint can reverse outright, but the stator limit bounds
    # both endpoints, so the swing cannot exceed twice the stall force.
    assert r["across_vec"].max() <= 2.0 * stall, (
        f"applied force jumped {r['across_vec'].max():.0f} N across a tick boundary, over "
        f"the {2 * stall:.0f} N a full current reversal can produce"
    )
    assert r["peak"] <= 1.02 * stall, f"peak force {r['peak']:.0f} N is above the stator limit"
    assert r["across_vec"].max() > 0.5 * stall, "no launch/release edge in the recorded run"

    bad = _substep_force_steps(inject_bus_cycle=True)
    assert bad["within_mag"].max() > mag_bound, (
        f"the 250 Hz bus limit cycle only moved the force {bad['within_mag'].max():.0f} N "
        f"per substep, inside the {mag_bound:.0f} N bound - this test can no longer see the "
        f"failure it exists for, so the bound needs re-deriving, not relaxing"
    )


def test_rotation_release_brakes_symmetric_with_linear():
    """Bug 3 (cold-start review): releasing Q/E must brake the spin about as crisply as a
    linear release stops — not coast ~40°. The angular brake path (asymmetric decel slew +
    anti-windup) rides max_alpha_decel, so a FULL-omega release settles in ~0.32 s /
    ~73° of coast, comparable to the ~0.24-0.44 s a full-speed linear release takes.

    Full omega is RobotParams.max_omega, not pi: pi is the robot code's clamp on a module
    surface speed, and the yaw rate that produces is pi / 0.41309 = 7.605 rad/s (see
    RobotParams.max_omega). The bounds below are re-derived at that rate and at the
    gyro-measured max_alpha_decel; they are not the old numbers relaxed."""
    rp = RobotParams()
    # (5.3, 4.0345) is `hub_blue`'s own centreline and the robot box overlaps it by 38 cm:
    # the spin was grinding on the hub, which cost 1.1 rad/s and lifted a wheel. It passed
    # only while the wheel-support rays granted 60 mm of reach; y = 0.8 is clear carpet.
    sim = _sim((2.0, 0.8, 0.0))
    c = Controls.zeros(1)
    c.chassis[0] = [0.0, 0.0, rp.max_omega]  # full CCW yaw-rate command.
    s = sim.state()
    for _ in range(60):
        s = sim.step(c)
    w0 = float(s.robot_vel[0, 5])
    assert w0 > 0.9 * rp.max_omega, f"never reached full spin (w0={w0:.2f} rad/s)"
    yaw0 = float(s.robot_pose[0, 2])

    c.chassis[0] = [0.0, 0.0, 0.0]
    stop_t = None
    for t in range(80):
        s = sim.step(c)
        if abs(float(s.robot_vel[0, 5])) < np.radians(3.0):
            stop_t = (t + 1) * TICK
            break
    # Both bounds are the envelope's own prediction plus the tracker-lag slack the old
    # bounds carried, re-evaluated at max_omega = 7.605 rad/s and max_alpha_decel = 26.4:
    # stop 7.605/26.4 = 0.288 s of envelope (measured 0.32); coast
    # 7.605^2/(2*26.4) = 62.8 deg of envelope (measured 73.2). The robot is spinning 2.42x
    # faster than the old pi command, i.e. carrying 5.9x the rotational energy, so the
    # absolute numbers grow; the ratio to the envelope does not.
    assert stop_t is not None, "rotation never stopped after Q/E release (coasting)"
    assert stop_t <= 0.40, f"rotation-release stop took {stop_t:.2f} s (floaty; want <= 0.40)"

    # Total coasted angle from release to rest (unwrapped).
    dy = float(s.robot_pose[0, 2]) - yaw0
    dy = (dy + np.pi) % (2 * np.pi) - np.pi
    coast_deg = abs(np.degrees(dy))
    assert coast_deg <= 80.0, f"rotation coasted {coast_deg:.1f}° after release (want <= 80°)"


def test_command_envelope_is_the_robot_code_envelope():
    """The two velocity caps ARE the 2026Rebuilt command clamps, and both were wrong in a
    way a policy would learn to exploit or would never discover.

    * Translation is a per-axis SQUARE (fromPercentToVelocity, SwerveSubsystem.java:266-267
      clamps vx and vy independently), so a held diagonal reaches max_vel*sqrt(2) = 4.95
      m/s. The sim used to enforce a 3.5 m/s disc, which truncated 6.1% of the ticks of
      2026-08-08_16-55-54 — a log on which the driver commanded 4.31 m/s.
    * Yaw is a rate of pi / L, not pi. The robot code's "omega" is a module surface speed
      (SwerveDrive.java:76-78 + Wheel.java:16), so the pi clamp executes as
      pi / 0.41309 = 7.605 rad/s. The Pigeon rate gyro peaks at 7.751 / 7.824 rad/s on
      2026-08-08_16-55-54 / actuallog.

    The exact-equality assertion is a tripwire: max_omega is a CCW-POSITIVE PHYSICAL yaw
    rate here, and a controller trained against this sim must multiply its omega by
    -L = -0.41309 before SwerveDrive.driveWithGyro. Anyone who "fixes" max_omega back to pi
    has silently changed that contract."""
    rp = RobotParams()
    lever = rp.frame / 2 * np.sqrt(2.0)
    assert rp.max_omega == np.pi / lever

    c = Controls.zeros(1)
    # Lanes and durations re-derived for the torque law: it needs ~4 s and ~14 m of runway
    # to converge on 3.5 m/s, so the old 140-tick run on the (2.0, 4.0345) lane measured how
    # fast the robot accelerates, not where its envelope is. y=5.7 is clear the length of
    # the field; the diagonal starts in the -x/-y corner for the longest diagonal run.
    sim = _sim((1.2, 5.7, 0.0))
    c.chassis[0] = [rp.max_vel, 0.0, 0.0]
    axis_peak = max(float(np.hypot(*sim.step(c).robot_vel[0, :2])) for _ in range(220))
    assert axis_peak == pytest.approx(rp.max_vel, abs=0.05), (
        f"single-axis command should saturate at max_vel, reached {axis_peak:.3f}"
    )

    sim = _sim((2.0, 1.0, 0.0))
    c.chassis[0] = [rp.max_vel, rp.max_vel, 0.0]
    diag_peak = 0.0
    for _ in range(255):
        st = sim.step(c)
        diag_peak = max(diag_peak, float(np.hypot(*st.robot_vel[0, :2])))
    # Two-sided: the diagonal must clearly beat the 3.5 m/s DISC the sim used to enforce,
    # and must not exceed the square's corner. It does not REACH the corner (4.625 of
    # 4.9497) because the field runs out before the drivetrain converges — the robot is
    # still accelerating when it reaches the far wall — so pinning equality here would be
    # pinning the length of the field, not the envelope. The margin is 1.25x rather than the
    # 1.35x this test shipped with before the battery increment, and the reason is the
    # runway, not the envelope: a pack that sags to its measured depth is 26% weaker at the
    # top of its range, so the same 9.3 m of diagonal now ends at 4.625 m/s instead of
    # 4.818. The claim under test — the envelope is a SQUARE, so a diagonal exceeds the
    # per-axis cap — is proved by 32%, and the law's own strength is pinned tightly and
    # separately in test_launch_rides_the_torque_law_not_an_accel_envelope.
    assert 1.25 * rp.max_vel < diag_peak <= rp.max_vel * np.sqrt(2.0) + 0.05, (
        f"diagonal reached {diag_peak:.3f}; must exceed the disc ({1.25 * rp.max_vel:.3f}) "
        f"and stay inside the square's corner ({rp.max_vel * np.sqrt(2.0):.3f})"
    )

    sim = _sim((5.3, 4.0345, 0.0))
    c.chassis[0] = [0.0, 0.0, rp.max_omega]
    yaw_peak = max(float(sim.step(c).robot_vel[0, 5]) for _ in range(90))
    assert yaw_peak == pytest.approx(rp.max_omega, abs=0.05), (
        f"full yaw command should reach max_omega CCW, reached {yaw_peak:.3f}"
    )


def test_default_lone_spawn_has_open_runway():
    """A default Config -- the simulator a driver actually opens -- must be able to drive.

    Regression: the lone auto-placed robot sat at the battleroom outer slot y = 6.769,
    which faces trench_blue_high_leg_lo. Full throttle downfield travelled 1.00 m, stopped
    dead on the deployed intake collider and thereafter only rotated in place, which read
    as "the drivetrain is broken". Every alliance structure shares one x line, so a
    starting-line slot either lines up with a trench opening or faces a solid wall ~1 m
    ahead; there is no "mostly clear" middle ground for this to drift back into.
    """
    cfg = Config(seed=0, match=MatchConfig(practice_mode=True), fuel=_MINIMAL_FUEL)
    sim = Sim(cfg)
    s = sim.reset(0)
    start = s.robot_pose[0, :2].copy()

    c = Controls.zeros(1)
    c.chassis[0] = [3.0, 0.0, 0.0]
    for _ in range(100):
        s = sim.step(c)

    travelled = float(s.robot_pose[0, 0] - start[0])
    assert travelled > 3.0, (
        f"lone default spawn {tuple(np.round(start, 3))} drove only {travelled:.3f} m "
        "downfield in 2 s -- it is aimed at field geometry, not open carpet"
    )
    assert float(s.robot_vel[0, 0]) > 2.5, (
        f"still moving at the end, not pinned: vx={float(s.robot_vel[0, 0]):.3f}"
    )
    assert abs(float(s.robot_pose[0, 1] - start[1])) < 0.05, "drifted out of its lane"
