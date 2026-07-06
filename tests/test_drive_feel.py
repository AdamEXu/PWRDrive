"""Drive-feel acceptance (drive-feel fix; DESIGN §3.5 command envelope).

Adam's complaint: "it's like there's 0 friction... the robot doesn't keep rolling
[i.e. it SHOULD stop]" and "you can keep going at a certain velocity into a wall sort
of when deaccelerating into a wall". Root causes fixed in drivetrain._command_envelope:

  * The command envelope was a SYMMETRIC 4 m/s² slew, so releasing the keys from full
    speed read as a 1.8 m coast. Braking now runs on the separate ``max_decel``
    envelope (wheels bite: ~0.85 mu*g) — release-stop is ~0.79 m / ~0.44 s.
  * The commanded-velocity integrator could wind up against a blocking contact (robot
    stalled at a wall, command still 3.5 m/s), so on release the tracker kept shoving
    at the full mu*N cap for ~0.9 s. The envelope is now anti-windup-clamped to within
    ``envelope_windup_band`` of the MEASURED velocity: a released robot at a wall goes
    dead in ~0.1 s, while a HELD shove still saturates the traction cap (defense
    pushing preserved — see test_pushing).

Scenario lanes (assets/field/rebuilt_2026.toml): the y=6.5 band reaches the red
alliance wall (x=16.541) clear of the outpost (y<1.54), depot (y~2.2-2.9) and tower
(y~3.5-4.6); the x=5.3 column is the clear free-driving lane used by test_traction.
scripts/feel_check.py prints these numbers (and PNG strips) for by-hand tuning.
"""

from __future__ import annotations

import numpy as np

from pwrdrive.config.models import Config, FuelConfig, MatchConfig, RobotEntry
from pwrdrive.core.sim import Controls, Sim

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
    envelope integrator and clears xfrc afterwards."""
    dt = sim._drivetrain  # noqa: SLF001
    saved = dt._cmd_vel.copy()  # noqa: SLF001
    dt.apply_substep(sim._data, sim._last_controls, sim._dt)  # noqa: SLF001
    f = sim._data.xfrc_applied[sim._body_ids[0], :2].copy()  # noqa: SLF001
    dt._cmd_vel[:] = saved  # noqa: SLF001
    sim._data.xfrc_applied[:] = 0.0  # noqa: SLF001
    return f


def test_release_stop_bites():
    """Full-speed key release stops like a swerve with wheels biting: ~0.6-0.9 m over
    ~0.4-0.55 s (pre-fix: 1.83 m / 1.02 s of coasting)."""
    sim = _sim((5.3, 1.0, 0.0))
    c = Controls.zeros(1)
    c.chassis[0] = [0.0, 3.5, 0.0]
    s = sim.state()
    for _ in range(60):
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
    assert stop_t <= 0.55, f"release-stop took {stop_t:.2f} s (floaty; want <= 0.55)"
    assert 0.5 <= stop_d <= 0.9, f"release-stop distance {stop_d:.2f} m (want 0.5-0.9)"


def test_accel_envelope_unchanged():
    """The ACCELERATION side stays on the robot-code 4 m/s² slew (robot_code.md §1):
    0 -> 3.4 m/s takes ~0.85 s envelope + tracking/latency, i.e. not before 0.8 s and
    comfortably under 1.1 s. Braking asymmetry must not have made launch snappier."""
    sim = _sim((5.3, 1.0, 0.0))
    c = Controls.zeros(1)
    c.chassis[0] = [0.0, 3.5, 0.0]
    t_34 = None
    for t in range(80):
        s = sim.step(c)
        if float(np.linalg.norm(s.robot_vel[0, :2])) >= 3.4:
            t_34 = (t + 1) * TICK
            break
    assert t_34 is not None, "never reached 3.4 m/s"
    assert 0.8 <= t_34 <= 1.1, f"0->3.4 m/s in {t_34:.2f} s (envelope should give ~0.9)"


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
    assert s.robot_pose[0, 0] > 15.9, "never reached the wall"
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


def test_wall_push_held_stays_firm():
    """Defense preserved: a HELD full-command shove into the wall keeps saturating the
    mu*N traction cap (~671 N) — the anti-windup clamp must not make robots limp."""
    sim = _sim((14.6, 6.5, 0.0))
    c = Controls.zeros(1)
    c.chassis[0] = [3.5, 0.0, 0.0]
    for _ in range(60):
        sim.step(c)
    forces = []
    for _ in range(75):  # 1.5 s of held stall shove
        sim.step(c)
        forces.append(float(_probe_planar_force(sim)[0]))
    rp = sim.config.robot_params
    cap = rp.wheel_cof * rp.mass * 9.81
    assert min(forces) > 0.85 * cap, (
        f"held wall shove sagged to {min(forces):.0f} N (cap {cap:.0f} N) — defense limp"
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
        if s.robot_pose[0, 0] > 16.0 and abs(float(s.robot_vel[0, 0])) < 0.3:
            hit_tick = True
            break
    assert hit_tick, "never stalled against the alliance wall"
    y_hit = float(s.robot_pose[0, 1])

    c.chassis[0] = [0.0, 0.0, 0.0]
    for _ in range(20):  # 0.40 s
        s = sim.step(c)
    assert abs(float(s.robot_vel[0, 1])) < 0.05, (
        f"still sliding along the wall at {s.robot_vel[0, 1]:+.2f} m/s after release"
    )
    # Drift bound 0.35 -> 0.40 m for the same reason the window widened: the truthful
    # release ramp covers a hair more tangential distance (still well under half a meter,
    # not a glide).
    assert abs(float(s.robot_pose[0, 1]) - y_hit) < 0.40, "slid too far along the wall"


def test_transitions_no_overshoot_or_rubber_banding():
    """Sprint -> strafe -> reverse-diagonal at full command: speed never exceeds the
    3.5 m/s envelope (no rubber-band overshoot), and the 90° strafe transition
    completes faster than the symmetric-envelope behavior (decel blending helps kill
    the old velocity component)."""
    sim = _sim((5.3, 2.0, 0.0))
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
    assert strafe_settle is not None and strafe_settle <= 1.1, (
        f"90° strafe transition took {strafe_settle} s (mushy; symmetric envelope was ~1.2)"
    )


def test_release_ramp_has_no_force_cliff():
    """Bug 4 (cold-start review): release braking must be a clean RAMP — no single-tick
    discontinuity in the commanded velocity or the applied drivetrain force, and the
    MEASURED per-tick decel must never exceed ~1.2x the max_decel envelope on any tick.

    Pre-fix, the anti-windup clamp snapped the commanded velocity onto the measured band in
    one substep the moment the measured velocity dropped under the command (e.g. touching
    resistance then releasing), which the velocity tracker read as a step change → a one-tick
    applied-force cliff (measured ~12 g). The fix clamps only the TARGET's lead over measured
    (rate-limited by the decel slew), so both the commanded velocity and the applied force
    move continuously and the measured decel rides the max_decel ramp."""
    rp_max_decel = 10.0  # RobotParams.max_decel default (m/s²).
    # Lane moved (5.3, 4.0345) -> (5.8, 1.0) for the CAD field geometry: the HUB shifted
    # ~0.6 m toward field center (blue hub now x[4.029, 5.223], y[3.438, 4.631]), so the
    # old spawn at x=5.3, y=4.0345 sat INSIDE the hub and the robot was ejected at reset.
    # The +x runway now runs up the y=1.0 lane, starting just right of the blue colliders
    # (bumper left 5.343 > 5.223) and staying clear of the neutral pile (y >= 3.12) and of
    # the red colliders (max x reached ~11.2 < 11.319) for the whole 80+15-tick run.
    sim = _sim((5.8, 1.0, 0.0))
    c = Controls.zeros(1)
    c.chassis[0] = [3.5, 0.0, 0.0]
    s = sim.state()
    for _ in range(80):
        s = sim.step(c)
    assert float(np.linalg.norm(s.robot_vel[0, :2])) > 3.4, "never reached cruise"

    c.chassis[0] = [0.0, 0.0, 0.0]
    dt = sim._drivetrain  # noqa: SLF001
    prev_v = float(np.linalg.norm(s.robot_vel[0, :2]))
    prev_f = float(np.linalg.norm(_probe_planar_force(sim)))
    prev_cmd = dt._cmd_vel[0, :2].copy()  # noqa: SLF001
    max_df = 0.0
    max_dcmd = 0.0
    max_decel = 0.0
    # 15 ticks of clean-carpet release (well clear of the far wall from this pose/heading).
    for _ in range(15):
        s = sim.step(c)
        v = float(np.linalg.norm(s.robot_vel[0, :2]))
        f = float(np.linalg.norm(_probe_planar_force(sim)))
        cmd = dt._cmd_vel[0, :2].copy()  # noqa: SLF001
        max_decel = max(max_decel, (prev_v - v) / TICK)
        max_df = max(max_df, abs(f - prev_f))
        max_dcmd = max(max_dcmd, float(np.linalg.norm(cmd - prev_cmd)))
        prev_v, prev_f, prev_cmd = v, f, cmd
    # Commanded velocity steps by at most the decel envelope per tick (no teleport). Allow a
    # hair over max_decel*TICK for the first braking tick's accel->decel blend.
    assert max_dcmd <= rp_max_decel * TICK + 0.02, (
        f"commanded velocity jumped {max_dcmd:.3f} m/s in one tick "
        f"(envelope budget {rp_max_decel * TICK:.2f}) — anti-windup teleport, not a ramp"
    )
    # Measured decel never exceeds ~1.2x the envelope on any tick (no physics cliff).
    assert max_decel <= 1.2 * rp_max_decel, (
        f"peak measured decel {max_decel:.1f} m/s² > 1.2x max_decel — single-tick cliff"
    )
    # Applied force moves continuously: the biggest per-tick jump is the initial 0->brake
    # kick (~mass*max_decel over the first tick), never a mid-ramp discontinuity.
    assert max_df <= 320.0, f"applied force jumped {max_df:.0f} N in one tick (force cliff)"


def test_rotation_release_brakes_symmetric_with_linear():
    """Bug 3 (cold-start review): releasing Q/E must brake the spin about as crisply as a
    linear release stops — not coast ~40°. The angular brake path (asymmetric decel slew +
    anti-windup) now rides max_alpha_decel, so a full-omega (pi rad/s) release settles in
    ~0.25 s / ~<=25° of coast (pre-fix: ~0.42 s / ~40°), comparable to the ~0.24-0.44 s a
    full-speed linear release takes to stop."""
    sim = _sim((5.3, 4.0345, 0.0))
    c = Controls.zeros(1)
    c.chassis[0] = [0.0, 0.0, np.pi]  # full CCW yaw-rate command.
    s = sim.state()
    for _ in range(60):
        s = sim.step(c)
    w0 = float(s.robot_vel[0, 5])
    assert w0 > 0.9 * np.pi, f"never reached full spin (w0={w0:.2f} rad/s)"
    yaw0 = float(s.robot_pose[0, 2])

    c.chassis[0] = [0.0, 0.0, 0.0]
    stop_t = None
    for t in range(80):
        s = sim.step(c)
        if abs(float(s.robot_vel[0, 5])) < np.radians(3.0):
            stop_t = (t + 1) * TICK
            break
    assert stop_t is not None, "rotation never stopped after Q/E release (coasting)"
    assert stop_t <= 0.32, f"rotation-release stop took {stop_t:.2f} s (floaty; want <= 0.32)"

    # Total coasted angle from release to rest (unwrapped).
    dy = float(s.robot_pose[0, 2]) - yaw0
    dy = (dy + np.pi) % (2 * np.pi) - np.pi
    coast_deg = abs(np.degrees(dy))
    assert coast_deg <= 27.0, f"rotation coasted {coast_deg:.1f}° after release (want <= 27°)"
