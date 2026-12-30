"""Pydantic config models (DESIGN §7).

Defaults live here in code; a checked-in TOML overrides selectively. The resolved
`Config` is immutable for a Sim instance's lifetime (DESIGN §3.2) and is written
verbatim into every session header (DESIGN §6).
"""

from __future__ import annotations

import itertools
import math
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Repo root: pwrdrive/config/models.py -> parents[2] == repo root.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_FIELD = _REPO_ROOT / "assets" / "field" / "rebuilt_2026.toml"


class ConfigError(ValueError):
    """Raised on an invalid resolved configuration that pydantic cannot catch on its own —
    e.g. a robot start pose that overlaps field collision geometry or another robot's spawn
    (validated at ``Sim.reset``, DESIGN §7)."""


class Alliance(StrEnum):
    RED = "red"
    BLUE = "blue"


class ControlSource(StrEnum):
    """Control source per robot (DESIGN §4). v1 implements human / idle; scripted &
    future policy/sitl slot into the same interface."""

    HUMAN = "human"
    IDLE = "idle"
    SCRIPTED = "scripted"


class ShotPolicy(StrEnum):
    """Only read with `match.rules = "old"`: under `miss_eject` a launch from outside the own
    alliance zone is a MAJOR foul, a pass too; under `refuse` none is. The manual's G407, only for
    a ball into the own hub, holds under both otherwise (`core/fouls.py`)."""

    REFUSE = "refuse"
    MISS_EJECT = "miss_eject"


class EventTierName(StrEnum):
    """Config-facing mirror of scoring.EventTier (config must not import core). Mapped to
    the core enum by the Sim at construction. Selects the Table 6-5 RP threshold row."""

    REGIONAL_DISTRICT = "regional_district"
    DISTRICT_CHAMP = "district_champ"
    CHAMPIONSHIP = "championship"


class SpinupCheck(StrEnum):
    BALL = "ball"  # before every ball
    BURST = "burst"  # before the first one, until the robot runs empty


class StickLayout(StrEnum):
    """Gamepad stick assignment (DESIGN §4). ``standard`` — LEFT stick translates, RIGHT
    stick rotates — is the default: it is what every twin-stick game does. ``4765`` is FRC
    4765's real driver layout (LEFT rotate, RIGHT translate, the FlightModule flight-stick
    convention) for drivers who want the competition muscle memory."""

    FRC4765 = "4765"  # RIGHT stick translate, LEFT stick X rotate (the real 4765 layout).
    STANDARD = "standard"  # LEFT stick translate, RIGHT stick X rotate.


class ControlsConfig(BaseModel):
    """Driver control settings (DESIGN §4). Stick layout for gamepad sources; the keyboard +
    mechanism controls (SPACE intake, X unclog) are fixed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Gamepad stick layout. Flip to ``4765`` for the real robot's inverted assignment.
    stick_layout: StickLayout = StickLayout.STANDARD
    # Give every human robot a controller slot even when its [[robots]] entry declares no
    # `pad`, so a plugged-in controller drives without a config edit. Robots whose slot has
    # no controller behind it fall back to the keyboard. False = only explicit `pad` slots.
    auto_bind_pads: bool = True


class SolverConfig(BaseModel):
    """Pinned solver settings (DESIGN §3.1). Single-threaded MuJoCo is mandatory —
    contact-island threading is a nondeterminism source. These are first-class config
    keys written into every session header."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    solver: str = "Newton"
    iterations: int = 20
    integrator: str = "implicitfast"
    cone: str = "pyramidal"
    jacobian: str = "sparse"
    warmstart: bool = True
    threads: int = 1
    timestep: float = 0.004  # fixed 4 ms physics step
    substeps: int = 5  # one 50 Hz control tick = 5 physics substeps


class DrivetrainGains(BaseModel):
    """Tunable velocity-tracking P gains for the swerve motion model (DESIGN §3.5).
    Seeded values; all calibratable from AdvantageScope logs later. The tracker is pure
    proportional (the traction cap is the real limit) — the derivative terms were always
    0 and unread, so they are not carried as config keys."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # N per (m/s) velocity error. Stiff on purpose — the mu*N traction cap is the real
    # force limit, so kp mostly sets the small-signal tracking lag (m * a / kp). 1600
    # keeps braking lag to ~0.36 m/s at the max_decel=10 envelope so a full-speed key
    # release stops in ~0.79 m (kp=800 dragged that out to ~0.94 m of glide); the
    # discrete loop stays well-damped (pole 1 - kp*dt/m ~= 0.89 at the 4 ms substep).
    # Under drive_model="module" this is split four ways (kp_linear/4 per module, applied
    # both along and across the wheel), so an aligned chassis sees exactly the same
    # stiffness as the holonomic path.
    kp_linear: float = 1600.0
    # Chassis path only: under drive_model="module" yaw torque is emergent from the four
    # module forces (stiffness 4*(kp_linear/4)*L^2 = 273 N·m per rad/s at L = 0.413 m), so
    # this gain has no reader there.
    kp_angular: float = 400.0  # N·m per (rad/s) error


class RobotParams(BaseModel):
    """Physical + kinematic robot parameters (DESIGN §3.4, §3.5). Mass 57 kg default;
    PathPlanner's 100.089 kg believed wrong (available as override). Command envelope
    from SwerveConstants (robot_code.md §1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # GUESS: this robot has never been put on a scale. Every force, traction cap, push
    # force and impact threshold in the project scales linearly with it, so it is the
    # second-largest open gap in docs/mechanism_parameters.md §8. Replace with the
    # pre-flight scale reading (docs/collection_protocol_v2.md §3).
    mass: float = 57.0  # kg, GUESS (competition robot + battery + bumpers)
    # kg·m² about z. NOT measured -- a component construction, because the superseded 4.0
    # ("box-consistent with 57 kg × 0.5842 m frame") sat BELOW the four modules alone and so
    # was not reachable by any real build:
    #   4 modules   24.0 kg at r = 0.41309 m (corner)                      4.10
    #   bumper set   6.8 kg, thin ring of side 0.9144 (m·a²/6)             0.95
    #   frame rails  8.0 kg, thin ring of side 0.5842                      0.46
    #   battery      5.9 kg at r ≈ 0.15 m                                  0.13
    #   rest        12.3 kg, uniform 0.60 m plate                          0.74
    #                                                                    ------
    #                                                                      6.38
    # PathPlanner's logged robotMOI = 6.883 lands 8% away, which is corroboration and not
    # evidence (it is that GUI's untouched default -- see DomainRandomization.moi). A
    # bifilar swing settles it in ten minutes and should replace this.
    # GUESS by the §0 grading rule: a construction out of component masses that are
    # themselves unweighed. It supersedes the 4.0 that docs/mechanism_parameters.md §6
    # still tabulates -- that table predates the spin-down work; do not reinstate it.
    moi: float = 6.4
    frame: float = 0.5842  # m, drive base width == length (square)
    bumper_length: float = 0.9144  # m, bumper box footprint x (frame + bumper thickness)
    bumper_width: float = 0.9144  # m, bumper box footprint y
    bumper_z_lo: float = 0.0635  # BUMPER ZONE low, 2.5 in
    bumper_z_hi: float = 0.14605  # BUMPER ZONE high, 5.75 in
    robot_height: float = 0.5  # m, superstructure box top (< 0.565 trench clearance)
    # Whether this drive base can cross a 2026 BUMP. It cannot reliably (it may get stuck,
    # high-centre or tip), so routing, the learned driver's routes, the safety filter and the
    # simulator keep it off them. Switch it on if the mechanism changes.
    bump_crossable: bool = False
    # ASSUMPTION, not measured: the speed it would hold over a bump if it could cross one.
    bump_max_mps: float = 1.5

    # Command envelope. Velocity caps are the robot-code command clamps (SwerveConstants,
    # robot_code.md §1); the four acceleration terms are MEASURED off the real robot —
    # see docs/swerve_envelope_calibration.md for provenance and method.
    #
    # Neither velocity cap means what its name suggests, and both were wrong before
    # 2026-08-09 (see docs/swerve_envelope_calibration.md §"envelope constants v2"):
    #
    #  * max_vel is a PER-AXIS clamp, not a speed limit. fromPercentToVelocity
    #    (SwerveSubsystem.java:266-267) clamps the x and y percent INDEPENDENTLY and
    #    scales each by kRobotMaxSpeed, so the reachable set is a SQUARE with a 4.950 m/s
    #    diagonal. The 3.5 m/s disc the sim used to enforce truncated 6.1% of the ticks of
    #    2026-08-08_16-55-54, on which the driver commanded 4.309 m/s and the robot
    #    reached 4.412 m/s.
    #  * max_omega is a physical yaw rate; kRobotMaxTurnSpeed is not. Teleop clamps its
    #    "omega" to pi (SwerveConstants.java:24), but the pwrup library spends that number
    #    as a module SURFACE SPEED — SwerveDrive.java:76-78 scales Wheel.normal to modulo
    #    omega and Wheel.java:16 defines normal = (pos.y, -pos.x) = -(z_hat x r). Every
    #    module of the square ABot base sits at radius L = frame/2*sqrt(2) = 0.41309 m, so
    #    the executed yaw rate is -omega_code / L and the clamp lands at pi / L.
    #    Cross-checked against the Pigeon rate gyro (PigeonGyro/velocity — the only
    #    yaw source in the logs that is not the drive encoders): peak 7.751 rad/s,
    #    p99 7.009, and 0.12% of enabled ticks above 7.6045 (transient impact spin; there
    #    is no command path above the clamp — kHeadingP/I/D have no readers). The wheel
    #    kinematics channel peaks at 8.868 only because scrub inflates it (regression
    #    slope 1.121 against the gyro at |omega| > 2), which is why the DERIVED value
    #    ships and the measured peak does not.
    #
    #    DEPLOYMENT OBLIGATION: this is a CCW-positive physical yaw rate in rad/s. A
    #    controller trained against this sim must multiply its omega by -L = -0.41309
    #    before handing it to SwerveDrive.driveWithGyro, or the robot will spin the wrong
    #    way at 2.42x the intended rate. See DESIGN.md §3.5.
    max_vel: float = 3.5  # m/s PER AXIS (square envelope, 4.950 m/s on the diagonal)
    max_omega: float = math.pi / (0.5842 / 2 * math.sqrt(2))  # 7.6045 rad/s = pi / L
    #
    # CHASSIS PATH ONLY. The four acceleration terms and the two windup bands below have no
    # reader under drive_model="module": they are measured OUTCOME statistics of the real
    # robot, and the module path derives the same outcomes forward from the motor. Imposing
    # both counts the plant twice. See the drive torque law block near the end of this class.
    #
    # Measured 2026-08-03 from actuallog.wpilog (158 s enabled, 50 Hz chassis velocity),
    # p95 of least-squares slopes over sliding 100/200 ms windows — the two window sizes
    # agree at p90/p95, so these are signal; raw 50 Hz differentiation is pure noise
    # (p99 ran to 46 m/s², well past the 11.8 m/s² mu*g ceiling).
    #
    # These REPLACE kRobotMaxLinearAcceleration=4.0 / kRobotMaxTurnAcceleration=pi, which
    # were copied from SwerveConstants but have ZERO readers in the robot code — no
    # SlewRateLimiter anywhere, SwerveMoveTeleop sends velocity straight through. The real
    # robot has no software accel limit in teleop; it is traction/torque limited, and it
    # accelerates ~1.5x harder (and rotates ~2.5x harder) than those dead constants implied.
    max_accel: float = 6.2  # m/s², measured p95
    # The two ANGULAR terms are re-derived (2026-08-09) from PigeonGyro/velocity, not from
    # the wheel-kinematics channel, and conditioned on the robot actually rotating. The old
    # 7.8/9.3 were a p95 over every enabled tick of actuallog, and most of those ticks are
    # not rotating at all — the statistic was diluted by idle time, not measured on the
    # envelope. Differencing consecutive raw 100 ms gyro records over ticks with
    # |omega| > 1 rad/s gives, as (spin-up p95, spin-down p95): 12.03/22.60 on
    # 2026-08-08_16-55-54, 13.41/28.26 on 17-17-19, and 15.92/28.28 on the very log the old
    # numbers came from. These are the three-log means. 100 ms differencing AVERAGES over
    # the window, so both are lower bounds on the instantaneous ceiling — the transfer-safe
    # direction. Spin-down exceeds spin-up for the same reason max_decel exceeds max_accel:
    # a stick release saturates the loop instantly while acceleration stays demand-limited.
    max_alpha: float = 13.8  # rad/s², gyro spin-up p95 (was 7.8)
    # Braking envelope. max_decel applies to the component of a command change that OPPOSES
    # the current commanded velocity (release, reversal, and proportionally for direction
    # changes); pure speed-up stays on max_accel. Braking is harder than acceleration
    # because the wheels bite — measured 8.1 vs 6.2 m/s², i.e. 0.69 mu*g, leaving the
    # velocity tracker 31% force headroom under the 671 N mu*m*g cap (no cap chatter).
    # Supersedes a hand-tuned 10.0 that was fitted to a 0.6-0.8 m stop-distance feel target
    # rather than to data; the real robot stops a little longer than that target.
    # GUESS, not a measurement, despite the "p95" label these two used to carry. The
    # distribution they are p95s of reaches -26.6 m/s² (0.1 s-smoothed dv/dt) and -35.08
    # m/s² per event against an 11.8 m/s² grip ceiling, and those extremes cannot be
    # separated from odometry artefacts without stator current or an IMU accel channel
    # (neither is logged). docs/policy_interface.md §2.5 consumes them as HARD action-space
    # bounds; until docs/collection_protocol_v2.md §0.2c lands, prefer the coupled bound
    # min(a0 - droop*|v|, mu*g) for braking as well as for acceleration.
    max_decel: float = 8.1  # m/s², GUESS (unidentified)
    max_alpha_decel: float = 26.4  # rad/s², GUESS (unidentified)
    # Envelope anti-windup (drive-feel fix): the commanded-velocity integrator is clamped
    # to within this band of the MEASURED chassis velocity each substep. Without it, a
    # robot stalled against a wall/robot "winds up" a commanded velocity the chassis never
    # reached, and on release the tracker keeps shoving at full cap until the envelope
    # ramps that phantom command back down (~0.9 s of post-release wall grind). The band
    # is sized ABOVE the tracker's force-saturation error (traction cap / kp_linear
    # ~= 0.42 m/s, torque cap / kp_angular ~= 0.69 rad/s), so a HELD shove still saturates
    # the mu*N cap — defense pushing is unchanged — while a released command collapses to
    # the (zero) measured velocity in ~0.1 s. Free driving never hits the band (tracking
    # lag stays well under it). Keep > cap/kp if gains are retuned.
    envelope_windup_band: float = 1.0  # m/s, |commanded - measured| planar clamp
    envelope_windup_band_omega: float = 1.0  # rad/s, angular analog

    # Traction (PathPlanner wheelCOF)
    wheel_cof: float = 1.2  # μ
    traction_cap_scale: float = 1.0  # tunable force-cap scale
    module_lever_arm: float = 0.413  # m, module lever arm for yaw-torque cap
    # Traction-cap normal-force ceiling, as a multiple of the robot's static weight
    # (m*g). The cap's normal force is the MEASURED contact normal on the robot's box
    # (so weight-transfer / slope reduce it) but during a hard collision — two robots
    # squeezing, a robot jammed into a wall — that measured normal spikes transiently to
    # many kN. Without a ceiling the traction cap would then license the PD tracker to
    # apply that same many-kN of tractive force, which (acting at the box centre while
    # the box base is pinned by the contact) becomes a tipping/launch moment and, in a
    # multi-body pile-up, drives a solver blow-up (qacc explosion). A robot's WHEELS
    # cannot transmit more tractive force than ~mu * (a few * mg) regardless of a
    # transient body-on-body squeeze, so the measured normal is clamped to this ceiling.
    # 4.0 leaves generous headroom for real weight-transfer (hard cornering / a nose-dive
    # off the BUMP) and preserves the free-drive + pile-plow contact behavior exactly,
    # while clamping the multi-kN body-on-body squeeze spikes (measured up to ~12 kN) that
    # otherwise inflate tractive authority and seed a solver blow-up. Set very high to
    # disable (recovers the pre-fix max(measured, weight) behavior).
    traction_normal_ceiling: float = 4.0  # x weight (m*g)

    # Uprightness gating of tractive authority (step-7 contact-stability fix). Wheels
    # only grip when the robot is actually on them:
    #  * The m*g FLOOR on the cap's normal force ("a flat robot always has full
    #    authority") applies only while the robot is near-level (up_z, the body z-axis'
    #    world-z component, >= traction_level_floor). A robot nosing up onto a ball
    #    pile / depot curb keeps only the traction its MEASURED carpet/field contacts
    #    support — so it cannot power itself over a pile it is climbing. 0.95 keeps the
    #    floor active through the 15 deg BUMP ramps (cos 15 = 0.966).
    #  * Command execution + wheel authority taper to zero between
    #    traction_upright_full and traction_upright_zero: a robot tipped past
    #    ~cos^-1(0.95) = 18 deg is coming off its wheels; past ~cos^-1(0.85) = 32 deg
    #    it has none — a tipped robot must not drive itself across the carpet or up a
    #    wall on its bumper edge. The band is deliberately narrow: a wheelie onto a
    #    depot curb develops in a few ticks and the drive must cut before momentum +
    #    drive can complete a flip (tuned on the curb-ram / depot-pile scenarios). The
    #    15 deg BUMP ramps (cos 15 = 0.966, brief crest overshoot stays >= 0.96 in a
    #    controlled crossing) sit inside the full-authority band.
    #  * As wheel authority fades, frame-on-carpet drag takes over: the robot's shell
    #    is a frictionless collider (condim=1, see model.py), so a fully tipped robot
    #    would otherwise glide forever. tipped_drag_mu is the Coulomb-style surrogate
    #    for chassis/bumper dragging on carpet, applied as pure braking (zero-velocity
    #    tracking) blended in as (1 - authority).
    # Feed the MEASURED per-wheel load transfer into the per-module friction circle.
    # OFF, and for the same reason `Sim2DParams.load_transfer_grip` is off (docs/sim2d.md
    # §2.3): the transfer is m*cg_height*a/(4*module_offset^2) and cg_height is an
    # unidentified estimate, so switching it on re-applies a plant effect the torque law
    # was already fitted through. Measured on scripts/sim/replay.py, 2026-08-08_16-55-54:
    # the unloaded axle's grip clips below what its own stator limit would deliver and
    # braking authority falls from 9.52 to 7.17 m/s^2 p95 against a real 9.45, taking
    # pooled vx RMSE 0.173 -> 0.230 m/s. Turn it on once cg_height is measured.
    # Load transfer itself is NOT gated by this: the wheel colliders carry it whatever this
    # says, so pitch, roll, tip-over and `module_ground_force`'s reported caps are real
    # either way. This flag is only whether the friction circle reads it.
    load_transfer_grip: bool = False
    traction_level_floor: float = 0.95  # up_z above which the m*g floor applies
    traction_upright_full: float = 0.95  # up_z at/above which authority is full
    traction_upright_zero: float = 0.85  # up_z at/below which authority is zero
    tipped_drag_mu: float = 0.35  # frame-on-carpet drag coefficient when off wheels
    # The same surrogate where the frame is riding the BUMP instead of the carpet. The BUMP
    # is HDPE, which is in the field for exactly this property: dry aluminium/polycarbonate
    # on HDPE runs mu 0.10-0.20 (handbook range for the pairing; the same reason UHMW is the
    # standard FRC wear strip), against 0.35 for a frame plate dragged over carpet. Charging
    # a high-centred robot the carpet coefficient locks it to the crest outright -- 196 N of
    # Coulomb brake against the ~30 N its unloaded wheels can still make.
    # DERIVED (material pairing), NOT MEASURED: no one has dragged this robot across a bump
    # with a scale on it, and the practice field has no bump to do it on.
    bump_drag_mu: float = 0.15
    # Where that drag acts: True where the belly touches, False at the centre of mass, None by the
    # field: at the centre of mass on rebuilt_2026.toml, so that its matches stay as they were.
    belly_drag_at_contact: bool | None = None

    command_latency_ticks: int = 1  # control-source latency queue depth (DESIGN §3.5)

    # --- Module azimuth (DESIGN §3.5) --------------------------------------------------
    # "chassis": the holonomic tracker — one planar force + one yaw torque, both applied
    # instantly in whatever direction the command asks for. "module": four real azimuth
    # states; each module's force lies along ITS OWN heading, which lags the command
    # through a first-order steer loop. The chassis path is retained only as an A/B
    # reference (scripts/sim/replay.py --drive-model) and is deleted once the drive torque
    # law lands.
    #
    # Why this matters for transfer: with an instant azimuth the sim will accept a 180 deg
    # direction reversal for free. The real robot takes ~0.6-0.9 s of azimuth travel for a
    # 90 deg reversal (measured: 74 traversals across 8 module-log combos, per-combo
    # medians 620-880 ms). Forward-kinematic reconstruction from the logged module states
    # shows the cost of ignoring it: chassis velocity RMSE 1.100 / 0.651 m/s with an
    # instant azimuth vs 0.857 / 0.484 with the actual one (2026-08-08_16-55-54 /
    # _17-17-19, driving spans only).
    drive_model: Literal["chassis", "module"] = "module"
    module_offset: float = 0.2921  # m; |x| = |y| of each module in the body frame
    # First-order steer loop theta_dot = steer_k * wrap(theta_cmd - theta), identified by
    # open-loop 0.5 s rollout against Wheels/*/currentAngle: per-module best K spans
    # 3.90-4.20 over 8 module-log fits, pooled RMSE 1.581 deg against a signal quantized at
    # 0.088 deg. Model selection on the same objective: first-order 1.581 deg, best pure
    # rate limiter 12.145 deg, instant azimuth 104.031 deg. Independent cross-check from
    # the robot's own gains (kTurnP=1.5*12 V/rot, kTurnD=0.12*12, G=25.9, 6380 rpm free
    # speed, SwerveConstantsTalonFX.java:131-133,149) predicts 4.13 1/s.
    steer_k: float = 4.0  # 1/s
    # Azimuth rate ceiling. WEAKLY identified and it essentially never binds: under angle
    # optimization |e| <= pi/2, so the P-loop's own maximum output is steer_k*pi/2 = 6.28
    # rad/s, which coincides with the measured ceiling (max slew over 100 ms windows
    # 293-347 deg/s across all 8 module-log combos). Rollout RMSE is flat at 350 deg/s
    # (1.603 vs 1.581 uncapped) and clearly worse at 220 deg/s (2.502) — so the low
    # "p95 205-220 deg/s" figure is the DEMAND distribution of steer_k*|e| under teleop,
    # not an actuator limit, and must not be used as the cap.
    steer_rate_max: float = 6.11  # rad/s (350 deg/s)
    steer_deadband: float = 0.026  # rad (1.5 deg); stiction, at the observability floor
    # EXTRA transport delay on the (angle, speed) module setpoint pair, on top of
    # command_latency_ticks. Applied to the PAIR, never to the angle alone, so the
    # optimizer's drive-sign flip always travels with the heading it was computed for.
    #
    # Zero, and that is a measurement, not a shortcut. The steer identification found one
    # tick (pooled rollout RMSE nd=0 -> 2.554 deg, nd=1 -> 1.581, nd=2 -> 2.446) but it
    # measured from the PUBLISHED setpoint (Wheels/*/requestedAngle) onward. The step
    # upstream of that — DriverStation joystick axes to published setpoint — is exactly
    # zero ticks: rebuilding each module's speed command from the logged axes and comparing
    # it to Wheels/*/requestedMps on the 20 ms grid gives RMSE 1.9e-16 m/s at lag 0 versus
    # 0.193 m/s at lag 1 (2026-08-08_16-55-54, n=3133; 4.3e-4 vs 0.168 on _17-17-19). So
    # the whole measured axis-to-azimuth path is ONE tick, which command_latency_ticks
    # already spends. Set this to 1 only if command_latency_ticks is set to 0.
    steer_delay_ticks: int = 0
    # Module angle optimization (reverse the target and negate the speed when the target is
    # more than 90 deg away). ON. This contradicts a widely-repeated claim that this robot
    # does not optimize, which reads WheelMoverTalonFX.java:144-147 —
    # `drive(Angle, LinearVelocity)`, the UNOPTIMIZED overload. That overload is not the
    # entry point: SwerveDrive.drive0 (SwerveDrive.java:79) calls
    # `wheel.getMover().drive(Vec2, double)`, i.e. WheelMover.java:52-57, which calls
    # optimizeVector (WheelMover.java:6-30) and only then delegates. Telemetry settles it:
    # max |wrap180(requestedAngle - currentAngle)| = 89.87 / 89.74 / 89.47 / 89.07 deg over
    # the four modules of 2026-08-08_16-55-54, with ZERO samples above 90 deg — impossible
    # if a 180 deg reversal were commanded as a 180 deg azimuth move.
    #
    # The comparison is against the SIMULATED azimuth, mirroring optimizeVector's use of
    # getCurrentAngle() (the measured angle, WheelMover.java:12): because the azimuth lags
    # by ~0.25 s the optimizer can flip mid-slew and reverse the drive sign partway through
    # a turn, which is observed 1-3 times per module per log.
    steer_optimize: bool = True

    # --- Drive torque law (drive_model="module") ---------------------------------------
    # ONE authority law: the Kraken's torque-speed line, driven by the robot's own Phoenix
    # VelocityVoltage loop, bounded by the two configured current limits and by what the
    # battery can deliver. Every acceleration property the sim has -- launch accel, the
    # droop with speed, terminal velocity, braking, stall push -- is an OUTCOME of it.
    # Nothing here is fitted to an acceleration statistic; see docs/drive_torque_law.md
    # for the derivation, the log evidence and the emergent-vs-identified comparison.
    #
    # Under this law max_accel / max_decel / max_alpha / max_alpha_decel and the two
    # envelope_windup_band terms have NO READER: they are measured OUTCOME statistics of
    # the real robot, so re-imposing them on top of a torque model that already produces
    # the same outcomes counts the plant twice (that double-count is what cost the azimuth
    # increment 0.357 -> 0.387 m/s of |v| RMSE). They stay live on the chassis path.
    #
    # Kraken X60, non-FOC datasheet point: 6000 rpm free, 7.09 N.m stall, 366 A stall.
    motor_kt: float = 7.09 / 366.0  # N.m per stator amp
    motor_resistance: float = 12.0 / 366.0  # ohm, winding + controller
    motor_ke: float = 12.0 / (6000.0 / 60.0 * 2 * math.pi)  # V per rad/s
    drive_gear_ratio: float = 4.94  # SwerveConstantsTalonFX.java:153
    wheel_radius: float = 0.0445  # m, kWheelDiameter/2 (:17)
    # Both limits are configured and both bind. WheelMoverTalonFX.java:65-70 applies
    # withStatorCurrentLimit(kDriveStatorLimit) and withSupplyCurrentLimit(kDriveSupplyLimit)
    # from SwerveConstantsTalonFX.java:127-128 -- 70 A and 30 A, both marked `// TEMP`, so
    # re-derive this model if the drive team changes them. kDriveCurrentLimit = 30 A (:43)
    # is NOT one of them: its only consumer is WheelMoverSpark.java:97.
    drive_stator_limit: float = 70.0  # A, torque ceiling (as configured)
    # Battery-side draw ceiling per module, MOTORING ONLY (Phoenix caps draw, not regen).
    # 14 A is NOT the 30 A the robot configures, and that is reported as a finding rather
    # than hidden: at 30 A this model over-delivers acceleration by ~50% at every speed on
    # the demand-gated binned median (7.71/6.14/4.25 m/s^2 against a measured 5.19/4.12/3.21).
    # Dropping drive_efficiency to ~0.6 to compensate fixes acceleration and then destroys
    # braking (8.2 against a measured 9.3) because braking is stator-limited and never sees
    # the supply cap at all, so no single scale on the 30 A law fits both ends.
    #
    # This value and battery_r_pack are JOINTLY identified, and neither is identifiable
    # alone -- that is why the battery increment moved both. Two independent observables
    # pin two different combinations of them:
    #   * acceleration pins the supply POWER, drive_supply_limit * V_bus, because the
    #     motoring branch is a power limit -- not the current on its own;
    #   * the logged bus voltage pins the SAG DEPTH, battery_r_pack * 4 * drive_supply_limit.
    # The torque increment had only the first and left the second free, which is how it
    # shipped a pack that sagged 1.25 V when the log sags 2.8. Correcting the resistance to
    # 0.050 ohm therefore forces the supply limit up by exactly the factor the bus falls,
    # 12 A * 10.234/8.68 = 14.1 -> 14 A, which holds the calibrated supply power fixed. It
    # is a consequence of the resistance, not a second fitted digit: every drivetrain metric
    # in scripts/sim/replay.py is unchanged across the pair (|v| RMSE 0.225/0.162 and yaw
    # 0.423/0.310 on the two logs, identical to three digits) while the bus RMSE falls
    # 0.934 -> 0.771 and 1.120 -> 0.916.
    #
    # The alternative hypothesis -- that the robot is simply heavier than the assumed 57 kg,
    # which is what PathPlanner's logged 100.089 kg would say -- is measurably WORSE, and
    # that is worth knowing: at mass 100 kg with the configured 30 A the same harness gives
    # |v| RMSE 0.332, a 280 ms lag and braking of 7.41, because mass rescales acceleration
    # and braking together while the data wants them separated. So this is a power limit,
    # not a mass error.
    #
    # Candidate mechanisms, none yet confirmed, all settled by logging getSupplyCurrent():
    # Phoenix supply-limit semantics this duty-cycle model gets wrong (the robot code sets
    # withSupplyCurrentLimit but never the SupplyCurrentLowerLimit/LowerTime pair that
    # Phoenix 6 v26.1.0 defaults on -- WheelMoverTalonFX.java:65-70); or thermal derating.
    # Both current limits are marked `// TEMP` in the robot code -- re-derive if they change.
    drive_supply_limit: float = 14.0  # A
    # The single torque-authority scale: the fraction of datasheet motor force that reaches
    # the carpet. 0.90 is a plain 2-stage-gearbox-plus-belt efficiency, and it is NOT the
    # free parameter that was calibrated -- drive_supply_limit is (see below). Only the
    # product drive_efficiency * (binding current) / mass is identifiable from these logs;
    # no per-module stator current is recorded. Logging getStatorCurrent() and
    # getSupplyCurrent() per module for one practice session collapses that degeneracy.
    drive_efficiency: float = 0.90
    # Phoenix Slot0, SwerveConstantsTalonFX.java:111-116. Units are per WHEEL rotation/s:
    # SensorToMechanismRatio is set to kDriveGearRatio (SwerveConstants.java:280), so the
    # "mechanism" Phoenix closes on is the wheel, and setSpeed converts m/s with the same
    # pi*kWheelDiameter (WheelMoverTalonFX.java:129-136).
    drive_kp: float = 0.5  # V per wheel-rot/s of error
    # The robot configures kDriveI = 1 with kDriveIZ = 0 -- a live integrator, no iZone --
    # and this model deliberately does NOT run it. Four per-module integral controllers on
    # a 3-DOF chassis are an over-determined set, and with no wheel-speed state all four are
    # fed the SAME rigid chassis projection, so nothing decouples them: they settle into a
    # mutually sustaining fight. Measured, releasing a full-omega spin: with kI = 1 the
    # robot never comes to rest, holding |omega| = 0.13 rad/s and |v| = 0.02 m/s
    # indefinitely with per-module stator currents of +16/-30/+16/-34 A; with kI = 0 it
    # stops in 0.28 s at exactly zero. On hardware each loop closes on ITS OWN encoder,
    # which is free to slip and scrub against the chassis, and that is what decouples them —
    # so this is a consequence of the model's declared no-wheel-state limitation, not a
    # disagreement with the robot code.
    #
    # What it costs: the loop's DC gain becomes (kV_w + kP_w)/(kP_w + kE_w) = 1.0066 instead
    # of exactly 1 — which is nearer the identified 1.034 than a perfect integrator is — and
    # the sim does not reproduce the real controller's overshoot on exit from saturation.
    # On the replay harness at the shipped configuration it is close to free: turning the
    # integrator back on moves |v| RMSE 0.225 -> 0.223 and 0.162 -> 0.159, yaw against the
    # Pigeon 0.423 -> 0.478 and 0.310 -> 0.270, and it inflates peak sim yaw past the
    # envelope (7.649 -> 8.408 rad/s against a 7.6045 clamp) and the vision path-length ratio
    # from 1.029 to 1.074. The integrator remains implemented (drivetrain._drive_force) and
    # switches back on the moment this is set non-zero.
    drive_ki: float = 0.0  # V per wheel-rot of accumulated error; robot code sets 1.0
    drive_kv: float = 0.6  # V per wheel-rot/s of setpoint
    # Battery. NOT a second authority law -- it is the supply the one law draws from, and it
    # is what makes the droop and the terminal velocity emergent instead of fitted.
    # V_bus = battery_v_oc - battery_r_pack * (total drivetrain supply current), with the
    # SAME resistance in both directions: regenerative braking pushes the bus back UP, and
    # that is measured, not assumed. On 2026-08-08_16-55-54 the bus median over ticks
    # decelerating harder than 5 m/s^2 is 12.63 V against an 11.59 V idle median, p90 13.55,
    # max 14.57 — and 4 modules regenerating 70 A at 3 m/s is ~99 A of charge, which this
    # resistance turns into +2.6 V. The ceiling is the measured maximum.
    #
    # WHY THE SAG IS THE POINT: the pack is what removes authority when a policy asks for
    # everything at once, and it is the only mechanism in this model that does. The measured
    # sag is not a rounding error -- on 2026-08-08_16-55-54 the bus median by driving phase
    # is 11.61 V idle, 11.35 V cruising, 11.87 V braking and 8.48 V ACCELERATING, all at the
    # same 1.5-2.5 m/s of module speed (scripts/sim/replay.py, ``bus_phases``/``bus_stats``,
    # which computes the phases from the real trace and applies them to both sides).
    #
    # v_oc is the pack's ENABLED, DRIVETRAIN-IDLE bus: at zero drivetrain draw this model
    # returns exactly v_oc, so that is the statistic it must equal. Measured 11.612 V on
    # 2026-08-08_16-55-54 and 11.235 V on _17-17-19; the shipped value is their mean. It
    # necessarily absorbs the standing mechanism load, because no pack-current channel
    # exists to separate them: PowerDistribution/TotalCurrent and /ChannelCurrent have ONE
    # record each in both logs, and SystemStats/BatteryCurrent is the roboRIO's own <=0.83 A
    # draw. That load is real and it is large -- Shooter/VelocityRPM never reaches zero
    # while enabled, and its median is 1503 RPM on the first log against 2355 on the second,
    # which is most of the 0.38 V that separates the two logs' idle buses. One line of
    # Logger.recordOutput(PowerDistribution.getTotalCurrent()) splits v_oc into a true
    # open-circuit voltage and an accessory current, and until it exists v_oc is a
    # per-session number, not a battery constant.
    #
    # r_pack is the whole path the roboRIO's voltage sense sees: cells + main breaker +
    # leads + PDH bus. 0.050 ohm is high for a healthy pack (0.011-0.013 ohm of cell ESR is
    # typical) and that is consistent with the rest of the log -- this pack browned out 39
    # times in _17-17-19 and lost 0.38 V of idle bus over the 21 minutes between the two
    # logs. It supersedes the 0.0260 ohm the torque increment fitted, which came from a
    # least-squares regression that used ONE resistance for both directions over every
    # enabled tick. That fit is biased low because the model over-predicts regen current
    # (braking is stator-limited, so it rides 70 A), and the regen samples pull the common
    # slope down: splitting the same regression by sign gives 0.052 ohm motoring against
    # 0.013 ohm regenerating on the first log and 0.054/0.023 on the second. Only the
    # motoring side is identifiable against acceleration, and it is the one that matters.
    battery_v_oc: float = 11.42  # V
    battery_r_pack: float = 0.0500  # ohm
    # Time constant of the bus's approach to V_oc - R_pack*draw. NOT IDENTIFIED, and shipped
    # as a stability requirement rather than a measurement -- the honest statement is that
    # these logs cannot resolve it and this value is inside the band they cannot exclude.
    # What the data says: sweeping tau against SystemStats/BatteryVoltage over both logs,
    # everything at or below the 20 ms NT/loop grid is indistinguishable (identical residual
    # to four digits); the residual RMSE then falls monotonically out to 120-200 ms, but
    # that is smoothing gain against a noisy reference, not physics -- over the same sweep
    # the ACCELERATING-phase bus median, which is what actually measures the sag depth,
    # moves the wrong way (8.81 V at tau = 0 to 9.57 V at 200 ms against a measured 8.48).
    # Two criteria pointing opposite ways across a range the grid cannot resolve is not an
    # identification. Independently, the bus's recovery after a drive burst has a t63 of
    # 50-60 ms (n = 7 and 12 bursts), which brackets this value from the physical side.
    # What DOES pin it: the explicit substep update needs dt/tau < 2/(1 + 4*R_pack/R_m) or
    # it limit-cycles (drivetrain._drive_force). 40 ms leaves 3.3x headroom on R_pack.
    battery_tau: float = 0.040  # s
    # The roboRIO's own brownout threshold, logged as SystemStats/BrownoutVoltage = 6.750 V
    # in both files, and a MODELLED TRIP rather than the clamp it used to be: below it the
    # outputs are disabled, the drivetrain and every mechanism stop drawing, and the pack
    # recovers (dynamics/swerve._step_brownout). The drivetrain alone still cannot reach it
    # -- the deepest bus over both replayed logs is 8.68 V -- which was always the point:
    # the real robot goes BrownedOut 39 times in _17-17-19 with a 6.794 V minimum, and the
    # gap is the mechanism load, which pwrdrive/dynamics/power.py now supplies.
    battery_v_floor: float = 6.75  # V, brownout trip
    # Release voltage and dwell. The roboRIO re-enables outputs above 7.5 V; the dwell is
    # NOT measured (nothing logs when authority returns) and is shipped as Phoenix's
    # enable-frame timeout, the slowest link in the recovery chain.
    battery_v_recover: float = 7.5  # V
    battery_recover_s: float = 0.10  # s
    battery_v_ceiling: float = 14.6  # V, measured max under regen (16-55-54)
    # Wheel side-force stiffness, N per (m/s) of lateral slip, per module -- the SLOPE of
    # the side force near zero slip only. Its magnitude is bounded by the module's friction
    # circle (drivetrain._apply_module), so this number sets how fast a wheel reaches
    # saturation, not how hard it can push: above v_lat = mu*N/(4*k) = 0.42 m/s the module
    # is a Coulomb skid and this gain has no further effect.
    # Two explicit-Euler poles bound it, and the ROTATIONAL one is the tighter:
    # translational 1 - 4*k*h/m = 0.89, rotational 1 - 4*k*L^2*h/moi = 0.83 at moi = 6.4.
    # Raising it needs k <= moi/(4*L^2*h) = 2344 to stay non-oscillatory in yaw, which is
    # still below the m/(4h) = 3562 the translational pole alone would allow.
    module_lat_kp: float = 400.0

    # --- Identified surrogate law (pwrdrive/sim2d/dynamics.py, drive_law="tracker") -----
    # The same four modules driven by the IDENTIFIED closed-loop response instead of the
    # forward motor model above. It is what buys the batched 2D host its throughput, and
    # it is a coarsening of the torque law, not a rival to it: the two are bounded against
    # each other by tests/test_shared_dynamics.py. These constants live here so there is
    # one home for them; the 3D sim does not read them under drive_model="module".
    drive_tau: float = 0.078  # s, identified closed-loop time constant AND the tracker
    # stiffness: k = (mass/4)/drive_tau per module makes the four-module chassis response
    # exactly dv/dt = (K*u - v)/drive_tau in the unsaturated regime.
    drive_gain: float = 1.034  # identified steady-state velocity gain K
    accel_a0: float = 7.34  # m/s^2, zero-speed acceleration ceiling
    accel_droop: float = 1.36  # 1/s, its droop with speed; terminal velocity is a0/droop
    # Centre-of-gravity height above the wheel contact patches. An ESTIMATE, never
    # measured, and it sets the tip margin in both simulators: the 2D host's quasi-static
    # load-transfer estimate, and in 3D the <inertial> offset plus the lever arm the
    # drivetrain applies each module's ground force through, so the overturning moment is
    # cg_height * F against a restoring m*g*module_offset. At the shipped numbers those
    # balance at 11.46 m/s^2, just under mu*g = 11.77 -- the tip margin is thin, which is
    # why this estimate is worth replacing with a measurement.
    cg_height: float = 0.25  # m
    # Azimuth encoder LSB, 1/4096 rotation. Measured exactly on both logs. OBSERVATION
    # only -- never fed back into the physics.
    steer_quantum: float = 2.0 * math.pi / 4096.0  # rad, 0.0879 deg
    steer_ratio: float = 25.9  # SwerveConstantsTalonFX.java:131-133

    gains: DrivetrainGains = Field(default_factory=DrivetrainGains)


class ObservationConfig(BaseModel):
    """The sensor model a POLICY sees (DESIGN §3.5). ``State`` stays ground truth — it is
    the recording row and the renderer's input — and this is a separate, deliberately
    imperfect view of it, read through ``Sim.observation()``.

    A transfer policy consumes observations, not truth: on hardware its yaw comes from a
    Pigeon with a bias that drifts, its pose from odometry that scrubs, and both arrive
    late. Training against truth teaches the policy to trust a signal the robot does not
    have. Every default here is the IDENTITY (no bias, no noise, no delay, unit scale), so
    the model is inert until either these fields or ``DomainRandomization`` turn it on.

    Provenance for every number is on the matching DomainRandomization field below; the
    measurements are on 2026-08-08_16-55-54 / _17-17-19 / actuallog.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    gyro_bias: float = 0.0  # rad/s, constant offset for the episode
    gyro_drift: float = 0.0  # rad/s per sqrt(s), random-walk sigma ON the bias
    gyro_noise: float = 0.0  # rad/s, 1-sigma white noise on the yaw rate
    # Sample-and-hold rate of the yaw-RATE channel. 0 = every control tick. The Pigeon's
    # getAngularVelocityZWorld arrives as a Phoenix status signal at a measured 100.0 ms
    # median period on both logs (p95 101/120 ms), so a policy reading yaw rate off that
    # signal sees a 10 Hz zero-order hold, not a 50 Hz one.
    gyro_hold_hz: float = 0.0
    vel_noise: float = 0.0  # m/s, 1-sigma white noise per field axis on reported velocity
    pose_noise: float = 0.0  # m, 1-sigma white noise per field axis on reported position
    # Odometry path-length scale: the estimator's travelled distance divided by the true
    # one. Wheel scrub makes it != 1 and its sign is manoeuvre-dependent (see the DR range).
    pose_scale: float = 1.0
    obs_latency_ticks: int = 0  # control ticks of delay on the whole observation vector


class DomainRandomization(BaseModel):
    """Per-episode randomization of everything this sim cannot identify (DESIGN §3.5).

    Sampled ONCE per ``Sim.reset`` from a dedicated RNG child stream (spawned LAST, so the
    fuel / match / shooting / chute streams stay bit-identical to a pre-DR build), plus two
    per-tick streams for the loop-overrun model and the sensor model. Same seed -> same
    draw -> same trajectory; ``dr_enabled=False`` reproduces the pre-DR bytes exactly.

    WHAT IS AND IS NOT RANDOMIZED. Every range below is either MEASURED (and then it is the
    measurement that is quoted, with the script that produced it) or a stated CONSTRUCTION
    bracket. Three things are deliberately NOT randomized and the reason is recorded with
    each: ``drive_stator_limit`` / ``drive_supply_limit`` (only the product
    efficiency*current/mass is identifiable, so randomizing three factors of one product is
    three parallel claims about one quantity -- ``drive_efficiency`` and ``mass`` carry it);
    ``module_lat_kp`` (only its slope near zero slip is free -- the force it can reach is
    the friction circle's, which ``wheel_cof`` already randomizes, so randomizing both is
    two claims about one quantity); and ``battery_tau`` (not identified at all, and it is
    what keeps the pack update stable).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = False

    # --- plant ------------------------------------------------------------------------
    # CONSTRUCTION bracket, not a measurement: nobody has put this robot on a scale. The
    # ceiling is the rulebook -- 125 lb (56.7 kg) of robot excluding bumpers and battery,
    # plus a ~6.8 kg bumper set and the 5.9 kg battery, is 69 kg all-in -- and the floor is
    # a light build. The shipped 57 kg is what the drive torque law was identified at, and
    # it is only identifiable as the ratio (authority / mass), which is exactly why this
    # range and dr_drive_efficiency overlap in effect. PathPlanner's logged
    # robotMass = 100.089 kg is excluded on evidence, not taste: at 100 kg with the
    # configured 30 A supply limit the replay harness gives |v| RMSE 0.332 against 0.225,
    # a 280 ms lag against a real 140, and braking of 7.41 against a measured 9.28.
    mass: tuple[float, float] = (50.0, 68.0)
    # CONSTRUCTION bracket about the shipped RobotParams.moi = 6.4, which is itself a
    # construction (see there). Floor: the four modules (4.10) plus a bare frame and bumper
    # ring, no superstructure -- 5.2. Ceiling: 8.8, the same construction with heavy 7 kg
    # corner modules and the rest as a uniform full-footprint plate. Note the ceiling is
    # ABOVE the 7.94 of a uniform 0.9144 m plate at 57 kg: this robot's mass is not uniform,
    # it is concentrated at the four corners, and a uniform plate is a bound only for a
    # uniform robot. PathPlanner logs robotMOI = 6.883, which is inside the bracket but is
    # NOT evidence: it is the PathPlanner GUI's own default, and `git log -p settings.json`
    # in 2026Rebuilt shows it arriving with the rest of the defaults (robotMass 74.089,
    # driveWheelRadius 0.048, driveGearing 5.143 -- none of which match this robot) and
    # never being edited. A bifilar pendulum settles it in ten minutes.
    moi: tuple[float, float] = (5.2, 8.8)
    # wheel_cof = 1.2 is likewise an untouched PathPlanner GUI default (same commit, same
    # evidence), never a measurement, and these logs put NO upper bound on it: forward
    # drive is torque-limited at every speed, never traction-limited, so the friction cap
    # is never the binding constraint at the shipped constants. The range is the usual
    # spread for roughtop/nitrile treads on FRC carpet, worn to fresh. It matters that the
    # floor is this low: the motor's stall push is 474 N, and mu*m*g falls below that at
    # mu = 0.85 (57 kg), so the bottom of this range is where the traction cap starts to
    # bind at all -- a policy trained only at 1.2 has never met a slippery carpet.
    wheel_cof: tuple[float, float] = (0.85, 1.35)
    # The single torque-authority scale (RobotParams.drive_efficiency). Only the product
    # drive_efficiency * (binding current) / mass is identifiable from these logs -- no
    # per-module stator current is recorded -- so this range is a plain mechanical-loss
    # bracket (a two-stage gearbox plus a belt is 0.85-0.95; the ends allow for kT error
    # and thermal derate) and the identification degeneracy is carried by ``mass`` above.
    drive_efficiency: tuple[float, float] = (0.80, 1.00)
    # Per-module spread about the episode's efficiency, uniform +-this. A CONSTRUCTION
    # number: one weak module (belt tension, a dragging bearing, a hot motor) is a real
    # failure mode that shows up as a yaw disturbance under pure translation, and a sim
    # with four identical modules never produces it. Nothing in these logs can measure it
    # (no per-module current), so it is small and stated rather than fitted.
    drive_efficiency_module_spread: float = 0.04
    # Pack open-circuit voltage. Measured per-session enabled drivetrain-idle bus: 11.606 V
    # on 2026-08-08_16-55-54 and 11.217 V on _17-17-19 -- the same pack, 21 minutes apart,
    # 0.39 V lower. That spread IS the reason this is randomized: v_oc is a per-session
    # number, not a battery constant, and it also absorbs the standing mechanism load (no
    # pack-current channel exists to separate them, see RobotParams.battery_v_oc). The
    # range is +-0.8 V about the two sessions' mean, which brackets both and a fresher pack.
    battery_v_oc: tuple[float, float] = (10.8, 12.4)
    # Pack internal resistance. Jointly identified with drive_supply_limit and not
    # identifiable alone; the sign-split regression of SystemStats/BatteryVoltage against
    # this model's own predicted supply current gives 0.052 ohm motoring on 16-55-54 and
    # 0.054 on _17-17-19, against the shipped 0.050. The range is +-50% about it, which is
    # the width of the ridge the two observables (acceleration pins the supply POWER, the
    # logged bus pins the SAG DEPTH) leave open. The ceiling is bounded by stability, not
    # by taste: the explicit pack update needs r_pack < (2*tau/dt - 1)*motor_resistance/4
    # = 0.156 ohm at the shipped tau, and Config._validate_domain enforces it.
    battery_r_pack: tuple[float, float] = (0.035, 0.075)
    # Steer-loop gain, per module. Three estimators on the same two logs disagree and this
    # range brackets all three: 2.94-3.19 1/s from a delay-free one-step regression of
    # dtheta/dt on wrap(requestedAngle - currentAngle) (8 module-log pairs, n ~ 7-12k each);
    # 3.49-3.78 with one tick of delay in the same regression; 3.90-4.20 from the 0.5 s
    # open-loop rollout fit the shipped 4.0 comes from. A delay inflates apparent gain,
    # which is exactly why the three disagree and why the sim randomizes over them rather
    # than picking one.
    steer_k: tuple[float, float] = (2.9, 4.3)
    # Per-module azimuth zero error (CANcoder magnet offset), uniform +-this, degrees. NOT
    # directly measurable from these logs -- the encoder is the only azimuth reference in
    # them, so an error in its zero is invisible to itself. The bracket comes from the one
    # observable proxy: the settled azimuth tracking error (setpoint still for >= 10 ticks)
    # has a per-module mean of +1.69/+2.54/+3.11/+2.09 deg on 16-55-54 and
    # +1.22/+0.65/+0.68/+1.50 on _17-17-19, i.e. a 0.4-0.7 deg spread BETWEEN modules about
    # a common-mode offset of 0.6-3.1 deg. 1.5 deg covers the between-module spread with
    # margin and sits well above the 0.0879 deg (1/4096 rot, measured exactly on both logs)
    # encoder quantization floor.
    module_angle_deg: float = 1.5

    # --- identified surrogate law (RobotParams.drive_tau .. cg_height) ------------------
    # MEASURED intervals from the same two logs the point estimates come from; the point
    # estimate is only the centre of the interval the robot was measured across, and a
    # policy that only ever sees the centre will not transfer. Read by the batched 2D host
    # (drive_law="tracker"); the 3D sim's torque law derives these outcomes forward from
    # drive_efficiency / battery_* / mass instead and does not draw them.
    #
    # No field here is post-multiplied by anything, so the support of every draw is exactly
    # the interval declared. Battery sag used to multiply accel_a0 and drive_gain and
    # pushed both outside their identified intervals (a0 to 5.11 against a floor of 6.0);
    # the identification measured a0 and K ACROSS real battery states, so sag is already
    # inside these numbers.
    drive_tau: tuple[float, float] = (0.055, 0.110)
    drive_gain: tuple[float, float] = (0.98, 1.06)
    accel_a0: tuple[float, float] = (6.0, 9.0)
    accel_droop: tuple[float, float] = (1.0, 2.0)
    # CONSTRUCTION bracket: cg_height is an estimate, so it is randomized wider than any
    # measured quantity here.
    cg_height: tuple[float, float] = (0.18, 0.32)
    # EXTRA steer transport delay on top of the 1-tick chassis command latency, so the
    # total spans the identified 1-2 ticks (0.02-0.04 s). See RobotParams.steer_delay_ticks
    # for why the shipped point estimate is 0.
    steer_delay_ticks: tuple[int, int] = (0, 1)

    # --- latency ----------------------------------------------------------------------
    # Command transport delay, ticks. 1 is the measured axis-to-module-setpoint path (see
    # RobotParams.steer_delay_ticks). The upper end covers what the identification could
    # NOT resolve: transport delay and the 78 ms first-order rise trade 1:1 at 50 Hz (the
    # drive-lag caveat -- "if the true actuation delay is one tick, the true tau is
    # ~58 ms"), and Phoenix's velocity signal may be up to ~20 ms stale on top of that
    # (no setUpdateFrequency call exists in 2026Rebuilt).
    latency_ticks: tuple[int, int] = (1, 3)
    # Loop-overrun model: with this probability per tick the robot code MISSES its 20 ms
    # deadline, and for the length of the overrun no joystick sample is taken, no drive0
    # runs, and the Talons hold their last module setpoint. Measured on the roboRIO's own
    # loop clock (NT:/AdvantageKit/Timestamp, int64 us): median dt 20.00 ms, p99 21.2,
    # and frac(dt > 25 ms) = 0.00124 / 0.00125 / 0.00058 across the three logs. This is
    # the LOOP clock, not the NT publish cadence -- the publish-interval statistic
    # (~4% over 30 ms) is dedup, and overstates jitter by ~35x.
    tick_overrun_p: float = 0.0012
    # Overrun length, in 20 ms ticks: geometric with this mean, truncated at the max.
    # Measured length distribution of the same events, dt rounded to whole ticks:
    # 16-55-54 n=16, mean 2.94, max 8; _17-17-19 n=10, mean 3.70, max 11; actuallog n=6,
    # mean 3.83, max 9 (the single longest stall in either file is 225 ms).
    tick_overrun_mean: float = 3.0
    tick_overrun_max: int = 10

    # --- observation / sensor realism -------------------------------------------------
    # Gyro rate bias, uniform +-this. Measured over contiguous stationary blocks (all four
    # module speeds < 0.03 m/s for >= 2 s, so a spin-in-place cannot leak in): 12 blocks on
    # 16-55-54 with block means in [-0.0032, +0.0003] rad/s, 15 blocks on _17-17-19 in
    # [-0.0010, +0.0022]. 0.005 covers every block observed with ~1.6x margin.
    obs_gyro_bias: float = 0.005
    # Random-walk sigma on that bias, rad/s per sqrt(s). Sized so a 150 s match accumulates
    # up to 0.0037 rad/s -- the same magnitude as the measured block-to-block bias spread
    # above (sd 0.0011 / 0.0008 rad/s within a session). Cross-checked against the only
    # independent heading reference in the logs: Global/pose yaw minus Pigeon yaw diverges
    # by 0.015 mrad/s over 1881 s on 16-55-54 and 1.54 mrad/s over 343 s on _17-17-19.
    obs_gyro_drift: tuple[float, float] = (0.0, 3.0e-4)
    # White noise on the yaw rate. Measured at rest over the same blocks: p1/p99 of the
    # reported rate are -0.0152/+0.0128 rad/s on 16-55-54 and -0.0178/+0.0401 on _17-17-19,
    # i.e. a 1-sigma of roughly 0.006-0.008 once the impact outliers are excluded.
    obs_gyro_noise: tuple[float, float] = (0.0, 0.010)
    # The yaw-RATE channel's sample-and-hold rate, drawn from this set. 100.0 ms median
    # period measured on both logs (and 100.0 ms while |omega| > 0.3 too, so it is the
    # Phoenix status-signal rate and not NT dedup); 0 is the alternative, a policy
    # differentiating the 20 ms rotation2d stream instead.
    obs_gyro_hold_hz: tuple[float, ...] = (0.0, 10.0)
    # Velocity noise. Measured module currentSpeed sd at rest is 0.0044-0.0060 m/s on both
    # logs; this range is ~3x that, because the dominant velocity error a policy sees is
    # not encoder noise but scrub, which obs_pose_scale carries.
    obs_vel_noise: tuple[float, float] = (0.0, 0.020)
    # Position noise, per field axis. Measured Global/pose scatter over stationary blocks:
    # median sd 0.0023 m (16-55-54) and 0.0050 m (_17-17-19), worst block 0.0385 m.
    obs_pose_noise: tuple[float, float] = (0.0, 0.030)
    # Odometry path-length scale. Measured as vision displacement over odometry
    # displacement on 0.5 s windows with > 0.2 m of travel: 0.9225 (16-55-54, n=2785),
    # 1.0279 (_17-17-19, n=2209), 0.9926 (actuallog, n=3062). It straddles 1.0 across
    # sessions, which is the point -- there is no correction to apply, only a spread to
    # be robust to.
    obs_pose_scale: tuple[float, float] = (0.90, 1.05)
    # Observation transport delay. The sim's own feedback is instantaneous; on hardware the
    # pose estimate is a CAN round trip plus a vision pipeline behind reality.
    obs_latency_ticks: tuple[int, int] = (0, 2)

    # --- intake wrist ------------------------------------------------------------------
    # Per-parameter intervals from docs/mechanism_parameters.md §1.2. They are NOT a
    # blanket +/-15%: each encodes how well that parameter is actually constrained
    # (wrist_a_down1 deserves +/-270%, wrist_w_up0 +/-13%), and the transit times the model
    # produces are randomized only by being its outputs -- randomizing them directly would
    # randomize the wrong thing.
    wrist_k_up: tuple[float, float] = (1.6, 2.5)
    wrist_k_down: tuple[float, float] = (3.2, 4.8)
    wrist_w_up0: tuple[float, float] = (0.19, 0.25)
    wrist_w_up1: tuple[float, float] = (0.06, 0.10)
    wrist_w_down_cap: tuple[float, float] = (0.72, 0.95)
    wrist_a_down0: tuple[float, float] = (2.4, 3.4)
    wrist_a_down1: tuple[float, float] = (0.1, 1.0)
    wrist_a_up: tuple[float, float] = (1.0, 1.5)
    wrist_a_brake: tuple[float, float] = (2.0, 3.0)
    wrist_tau_s: tuple[float, float] = (0.03, 0.07)
    wrist_deadband_rot: tuple[float, float] = (0.004, 0.008)
    wrist_deadtime_s: tuple[float, float] = (0.02, 0.10)
    wrist_u_bottom: tuple[float, float] = (0.000, 0.008)
    # MIDDLE is a discrete choice, not an interval: it was 0.17, then 0.15 (Mar 15), then
    # 0.10 (Mar 28). T_down and T_up are both functions of it -- 0.21 s vs 0.64 s of raise
    # time to u_safe -- so a policy that only ever saw one of them has not met the robot.
    wrist_u_mid: tuple[float, ...] = (0.100, 0.150)

    @model_validator(mode="after")
    def _validate_ranges(self) -> DomainRandomization:
        for name in (
            "mass",
            "moi",
            "wheel_cof",
            "drive_efficiency",
            "battery_v_oc",
            "battery_r_pack",
            "steer_k",
            "drive_tau",
            "drive_gain",
            "accel_a0",
            "accel_droop",
            "cg_height",
            "latency_ticks",
            "obs_gyro_drift",
            "obs_gyro_noise",
            "obs_vel_noise",
            "obs_pose_noise",
            "obs_pose_scale",
            "obs_latency_ticks",
            "wrist_k_up",
            "wrist_k_down",
            "wrist_w_up0",
            "wrist_w_up1",
            "wrist_w_down_cap",
            "wrist_a_down0",
            "wrist_a_down1",
            "wrist_a_up",
            "wrist_a_brake",
            "wrist_tau_s",
            "wrist_deadband_rot",
            "wrist_deadtime_s",
            "wrist_u_bottom",
        ):
            lo, hi = getattr(self, name)
            if hi < lo:
                raise ValueError(f"dr.{name} = ({lo}, {hi}) is inverted (hi < lo)")
        if not self.wrist_u_mid:
            raise ValueError("dr.wrist_u_mid must offer at least one setpoint")
        if self.latency_ticks[0] < 0 or self.obs_latency_ticks[0] < 0:
            raise ValueError("latency tick ranges must be non-negative")
        if not 0.0 <= self.tick_overrun_p <= 1.0:
            raise ValueError("dr.tick_overrun_p must be a probability")
        if self.tick_overrun_mean < 1.0 or self.tick_overrun_max < 1:
            raise ValueError("dr.tick_overrun_mean/max must be at least one tick")
        if not self.obs_gyro_hold_hz:
            raise ValueError("dr.obs_gyro_hold_hz must offer at least one rate")
        return self


class FuelConfig(BaseModel):
    """Fuel pool physics + staging (DESIGN §3.6, manual.md §4).

    Physics seeds are empirical/tunable (the manual gives only diameter and a mass
    range). Contact params were tuned in build step 2 against the acceptance behaviors:
    pile-parting without popcorn, carpet coast-down of a few meters, piles at rest
    actually resting, no tunneling/embedding.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    pool_size: int = 504  # fixed MJCF body pool; up to 600 at champs (manual p43)
    mass: float = 0.215  # kg, midpoint of the manual's 0.203-0.227 range
    diameter: float = 0.15  # m (5.91 in)
    restitution: float = 0.3  # mapped to contact solref damping ratio at build time
    sliding_friction: float = 0.6
    torsional_friction: float = 0.002  # m (MuJoCo torsional coeff; needs condim >= 4)
    # Two ways to make a shoved ball coast a few meters instead of gliding forever:
    #  * condim >= 6 + rolling_friction: true Coulomb rolling resistance
    #    (decel ~= rolling_friction/radius * g ~= 0.52 m/s^2 at 0.004). Most physical,
    #    but pyramidal condim-6 contacts cost ~2x solver time at 500 balls — measured
    #    349 vs 725 steps/s on the M3 Max — which busts the 1.5x realtime gate.
    #  * condim 3 + linear_damping: viscous drag on the ball's LINEAR dofs only
    #    (injected into dof_damping post-compile; a plain joint damping attr would
    #    also crush angular velocity and make balls skid-brake at mu*g). Coast
    #    distance from speed v is ~ v * mass / linear_damping (exponential decay).
    # Default: the cheap model, tuned to ~3.5 m coast from 2 m/s.
    condim: int = 3
    rolling_friction: float = 0.004  # m; only active when condim >= 6
    linear_damping: float = 0.12  # N*s/m on linear dofs; only active when condim < 6
    # 0.01 (vs the softer 0.02) is ~25% faster under full-scene plowing load (stiffer
    # contacts converge in fewer Newton iterations) and halves rest penetration.
    # Still >= 2 * the 4 ms timestep. The restitution map is calibrated at this value.
    solref_timeconst: float = 0.01  # s, contact stiffness timeconst
    solimp: tuple[float, float, float] = (0.9, 0.95, 0.001)
    # Robot-ball contact override (explicit MJCF pairs; step-7 wedge-blocker fix).
    # Without it, priority resolution gives robot-ball contacts the robot's near-rigid
    # default solref (0.02, 1): a foam ball trapped between two 57 kg boxes then
    # transmits rigid wedge forces across a 265:1 mass ratio — an ill-conditioned
    # contact problem that seeded solver energy injection (robots >100 m/s). The ball
    # is foam: these params let it compress (~half a radius under kN-scale load) and
    # squirt out instead. timeconst 0.04 (10x the 4 ms step) = ~9x softer than the
    # robot default; dampratio 1.0 = dissipative crush, no rebound; solimp saturates
    # at 0.9 over an 0.08 m width so the contact never goes rigid however deep the
    # squeeze. Ball-ball / ball-carpet / ball-field contacts are unaffected.
    robot_ball_solref: tuple[float, float] = (0.04, 1.0)
    robot_ball_solimp: tuple[float, float, float] = (0.5, 0.9, 0.08)

    # Staging (manual p42-43, Fig 6-2/6-3)
    depot_count: int = 24  # per DEPOT (x2)
    chute_count: int = 24  # per OUTPOST CHUTE (x2), staged CHUTE_QUEUED
    preload: int = Field(default=8, ge=0, le=8)  # per robot (manual cap: 8)
    # Neutral-zone staging box: 206.0 x 72.0 in centered on the field center, split by
    # the center line (manual Fig 6-3). Long axis runs along field width (y).
    neutral_box_wide: float = 5.2324  # m, along y
    neutral_box_deep: float = 1.8288  # m, along x (across the center line)
    # A ball whose CENTER passes this far outside the field rectangle (or this far below
    # the carpet) is out of play and goes back to the human player -- FuelSystem
    # .recover_out_of_bounds. Balls do leave: a pile squeeze lobs one clean over the 0.508 m
    # guardrail at z = 1.78 m, and before this existed it stayed IN_PLAY forever outside the
    # field, so a long match slowly ran out of game pieces. One ball radius past the wall is
    # the point of no return -- a ball still touching the field can be knocked back in.
    # Negative disables the recovery entirely (for tests that want the old behaviour).
    out_of_bounds_margin: float = 0.075  # m
    stage_pitch: float = 0.16  # m, staging lattice pitch (> diameter)
    stage_jitter: float = 0.004  # m, max |uniform| jitter; must stay < (pitch - d) / 2
    settle_time: float = 0.4  # s of deterministic pre-settle physics inside reset()


class IntakeConfig(BaseModel):
    """Physical intake capture model (DESIGN §3.6). The capture volume is a box in the
    robot frame at the intake mouth; a ball inside it while the intake is deployed +
    running for `dwell_ticks` control ticks passes a seeded per-tick capture roll."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Mouth reference point in the robot frame (x forward, z up from body center; body
    # center sits at robot_height/2 above carpet). It anchors the extake spawn pose and the
    # mouth end of the flow-through path polyline. It is NOT the capture volume: capture is
    # a point-to-capsule test against the LIVE intake collider (see ``capture_reach``).
    capture_center: tuple[float, float, float] = (0.58, 0.0, -0.175)
    dwell_ticks: int = 3  # 60 ms in the mouth before the first capture roll
    # Per-tick roll probability once dwelled. 0.35 makes capture speed-dependent in a
    # tasteful way: at 2.5 m/s a ball transits the mouth in ~5 ticks -> ~58% capture
    # (fast plowing mostly shoves), while at <= 1 m/s capture is near-certain.
    capture_rate: float = 0.35
    # Speed dependence (Adam, on real hardware feel): "you can't intake when moving really
    # really fast, balls just bounce off the intake sometimes, the throughput isn't good,
    # balls get stuck inside of the intake if you go too slowly". There is a sweet spot —
    # too fast and the roller cannot accelerate the ball to robot speed before it is
    # overrun, too slow and nothing drives it through the intestine.
    #
    # Approach speed is the robot's velocity component along its own +x (intake forward),
    # relative to the ball.
    # GUESS: fitted to Adam's description of intaking feel, never to data. There is no
    # ball sensor, no roller encoder and no limit switch anywhere in the flow-through path,
    # so ball count is provably unobservable in the existing logs (three independent tests,
    # docs/mechanism_parameters.md §2) and M4c is the only route to calibrating this.
    capture_v_good: float = 1.1  # m/s, GUESS -- top of the full-rate capture band
    capture_v_falloff: float = 0.9  # m/s, scale over which capture decays above v_good
    capture_rate_min: float = 0.04  # floor at very high approach speed
    # Below this, the ball is in the mouth but nothing is pushing it through, so it jams
    # at the intake instead of transiting.
    jam_slow_v: float = 0.45  # m/s
    jam_slow_extra: float = 0.34  # added to jam_intake_rate at zero approach speed
    # APPROACH ANGLE. The speed band above is scalar; direction matters independently.
    # Strafing past a ball sweeps it ALONG the roller bar and out the side instead of into
    # the intestine, so the capture rate carries a cosine lobe on the angle between the
    # chassis velocity and the intake's own +x. Exponent 1.5 puts a 45 deg crab at 0.59x and
    # a pure strafe at 0. GUESS, same provenance as the speed band (M4c calibrates both).
    capture_angle_power: float = 1.5
    capture_angle_min_v: float = 0.25  # m/s below which velocity has no meaningful direction
    # Slack beyond roller-surface contact within which the roller still drags a ball in.
    # 0 = the roller has to touch it: the capture test is a point-to-capsule distance against
    # the LIVE intake collider (model.intake_collider_pose at the current wrist angle), not a
    # box on a forward projection, so nothing is ingested through clear air and the reach
    # follows the arm. Keep it at 0 unless there is a reason to be generous — at the MID idle
    # setpoint the roller clears a ball resting on the carpet by only 19 mm, so a few
    # centimetres of slack here would let a stowing robot keep intaking.
    capture_reach: float = 0.0  # m
    # A failed capture above the band EJECTS the ball. Below the band a failed roll just
    # leaves it in the mouth to be re-rolled, which is the roller visibly working on it.
    #
    # This threshold is the SAME PHYSICAL FACT as ``capture_v_good`` and must not drift away
    # from it: the band's top is where the roller stops being able to accelerate the ball,
    # and being overrun is what throws the ball out. At the old 0.7 the eject fired INSIDE
    # the band, so a 1.0 m/s approach — the middle of the sweet spot, where the model claims
    # capture is near-certain — failed 65% of the time and then sat out a refractory.
    bounce_min_v: float = 1.1  # m/s; keep equal to capture_v_good
    # An overrun ball is squeezed out of the MOUTH, not knocked back down the field: the
    # robot is still driving forward over it, so an eject that only reverses the ball leaves
    # it pinned against the bumper for the whole refractory (visibly: the roller runs, the
    # ball touches it, and nothing happens for a third of a second). It has to clear the
    # roller bar sideways, which means a lateral speed with a FLOOR, not a zero-mean scatter.
    bounce_restitution: float = 0.45  # fraction of the approach speed lost to the roller
    bounce_lateral: float = 0.35  # m/s of |uniform| lateral spread above the floor
    bounce_lateral_min: float = 0.9  # m/s floor, enough to clear the half-bar in one pass
    bounce_pop: float = 0.6  # m/s up the face of the roller
    # Only as long as the eject needs to physically separate; NOT a hidden dice-roll timer.
    bounce_cooldown_s: float = 0.12
    # Task spec: "tunable hopper capacity, default 8+". 12 keeps the default preload
    # (8) legal while leaving headroom so intaking is demonstrable out of the box.
    hopper_capacity: int = 12
    extake_interval_ticks: int = 5  # one ball per interval while extake held (10/s)
    extake_speed: float = 1.5  # m/s nominal ejection speed (robot +x)
    extake_jitter: float = 0.2  # m/s max |uniform| seeded velocity jitter (x and y)


RobotIndex = Annotated[int, Field(ge=0)]


class _OurPart(BaseModel):
    """A part only our robot has. `robot`: the one that has it, or a list of them."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    robot: RobotIndex | tuple[RobotIndex, ...] = 0

    @property
    def robots(self) -> tuple[int, ...]:
        return (self.robot,) if isinstance(self.robot, int) else self.robot

    def on(self, robot: int) -> bool:
        return self.enabled and robot in self.robots


class OurIntakeConfig(_OurPart):
    """Our robot's own intake (core/our_intake.py), in place of IntakeConfig's for the robots that
    have it. `enabled = false` restores the old one exactly.

    Sizes stay inside the old roller bar's envelope (front 0.636 m, width 0.674 m), so what the
    robot fits through and stands off is unchanged. Speeds and rates are those of published 2026
    robots, see docs/our_intake.md; they are not measurements of ours."""

    # Geometry in the robot frame with the arm down, z above the carpet.
    half_width: float = 0.337  # m, between the side plates
    roller_x: float = 0.598  # m
    roller_z: float = 0.163  # m, its underside presses a 150 mm ball down by 25 mm
    roller_radius: float = 0.038  # m
    plate_x: tuple[float, float] = (0.457, 0.615)  # m, back and front of the side plates
    plate_radius: float = 0.008  # m

    # Roller drive: surface speed, and what one motor at a 40 A limit pushes at the surface.
    surface_speed: float = 6.0  # m/s
    reverse_speed: float = 3.0  # m/s
    roller_force: float = 70.0  # N
    roller_mass: float = 0.8  # kg, the turning parts as seen at the surface
    stiffness: float = 1600.0  # N/m, ball and wheels together
    damping: float = 15.0  # N s/m
    friction: float = 0.8
    centring: float = 0.5  # sideways share of the surface speed, from the outer mecanum wheels
    centring_band: float = 0.10  # m off the middle over which it builds up
    plate_stiffness: float = 3000.0  # N/m

    # What the lane inside can take: a ball held against the bumper, near enough to the middle.
    throat_x: float = 0.55  # m
    throat_half: float = 0.20  # m
    grip_speed: float = 2.0  # m/s against the robot; a faster ball bounces off the bumper first

    # The lane, over the bumper to the turret. Balls keep one diameter apart in it, so it takes
    # lane_speed / diameter of them a second. The last diameter runs at `turret_feed`, None for the
    # slower feed of MechanismConfig.
    lane_points: tuple[tuple[float, float, float], ...] = (
        (0.540, 0.0, -0.175),
        (0.515, 0.0, -0.090),
        (0.440, 0.0, 0.000),
        (0.250, 0.0, 0.010),
        (0.080, 0.0, 0.030),
        (-0.007431, -0.004719, 0.250),
    )
    # A ball on its own takes 0.5 s to the launch (video of ours, 0.25 to 0.8 s). NOT MEASURED: the
    # rate a full supply keeps up. turret_feed / diameter = 4.6 balls/s is assumed from gaps of
    # 0.083 s and 0.20 s, each seen once, 3 balls in 0.6 s, and wheels that take 0.20 to 0.30 s to
    # recover from a ball.
    lane_speed: float = 2.10  # m/s
    turret_feed: float | None = 0.69  # m/s
    shift_speed: float = 1.2  # m/s, at which a ball taken off the middle joins the lane

    jam_rate: float = 0.005  # P(a ball sticks as it enters)
    jam_rate_abreast: float = 0.03  # the same with a second ball at the throat
    jam_end_rate: float = 0.01  # P(it sticks at the turret)
    jam_clear_s: float = 0.8  # s, mean, in which the running wheels work it loose

    # The bar against walls and robots: a crash bar and not a spring.
    collider_solref: tuple[float, float] = (0.02, 1.0)
    collider_solimp: tuple[float, float, float] = (0.9, 0.95, 0.005)


class MechanismConfig(BaseModel):
    """Flow-through game-piece path (the "intestine") — the REAL FRC 4765 mechanism.

    Adam's ground truth: the robot has NO hopper and NO separate shoot control. A captured
    ball enters the flow-through path, transits it, and AUTO-FIRES out the turret. Balls
    occasionally JAM (stuck in the intake mouth, or stuck at the intestine end); a jam
    blocks the path and NOTHING clears it on its own — only a newly intaked ball driven up
    against the jammed chain shoves it through (with a chance the shover jams itself), or
    the driver hitting extake (X), the real ``Unclog`` (robot_code.md §8), which
    reverse-ejects the frontmost ball out the intake.

    The FuelState enum keeps its ``HOPPERED`` value for wire/schema stability, but it now
    means "in the robot's flow-through path" (DESIGN §3.6, mechanism rebuild).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Flow-through capacity: intake mouth + intestine + feed. Small + physical (Adam: "we
    # don't have a hopper"). A captured ball is refused when the path is full.
    path_capacity: int = 3
    # Seconds a ball spends transiting an OTHERWISE EMPTY intestine before it reaches the
    # end and (if fire is legal) AUTO-FIRES. Sets the feed speed, path_length/transit_time;
    # a ball behind another one takes longer, because the path is a serial queue.
    #
    # MEASURED, via the one number the real robot does emit per ball. With the path a serial
    # queue the transit time is not free: consecutive shots are one ball diameter of feed
    # travel apart, so the p05 inter-shot gap of 0.44 s over 395 gaps
    # (mechanism_parameters.md §2) pins the feed at 0.15 / 0.44 = 0.341 m/s, and the 0.749 m
    # route at 2.20 s. That gap is the FEED's, not the flywheel's — the per-ball velocity dip
    # is the same fraction at a 0.3-0.5 s cadence as at > 3 s, so the wheels are fully
    # recovered even at the fastest cadence ever observed and cannot be what spaced the shots.
    # The old 0.6 s was a hand-set prior; it fed 6.9 balls/s, three times the ceiling the
    # robot has ever demonstrated, and it put a ball through the robot faster than a driver
    # could see it happen.
    transit_time: float = 2.20
    # ASSUMED. A robot without storage (RobotEntry.stores_balls) that was stopped with balls inside,
    # by being disabled, starts again with this chance that the front one is stuck. The owner says
    # only that holding balls "increases chances of a clog"; nothing in the logs measures it.
    restart_clog_rate: float = Field(default=0.30, ge=0.0, le=1.0)
    # The intestine's actual route through the robot, as a polyline in the robot BODY frame
    # (x forward, z up from body center), mouth first, turret muzzle last. Arc length along
    # it is the queue coordinate: balls occupy the path serially at one fuel diameter of
    # pitch and cannot pass each other, and a carried ball is drawn at its own arc length,
    # so it stays a visible object inside the robot for the whole transit.
    #
    # DERIVED, not measured. The end points are pinned by geometry that IS known -- the
    # mouth end sits at ``intake.capture_center`` (the deployed roller, CAD) and the turret
    # end at ``shooting.turret_offset``, the CAD turret pivot, so a ball finishes transit
    # exactly where the flywheel takes it and is then launched from the hood a muzzle_radius
    # further out. The two interior points are a plausible route between them, not a CAD
    # trace of the real intestine. Its length is what matters for behaviour: it sets queue
    # throughput and how far a shove has to travel.
    path_points: tuple[tuple[float, float, float], ...] = (
        (0.58, 0.0, -0.175),
        (0.30, 0.0, -0.165),
        (0.08, 0.0, -0.060),
        (-0.007431, -0.004719, 0.147),
    )
    # Jam roll rates (seeded, per event). Modest by default so jams are an occasional
    # texture, not a constant nuisance.
    # GUESS: hand-set prior. STALL_WARNING and every FAULT/* bit are false in all 35 March
    # logs for CAN 33 and 34, so ball-path jams are invisible to those controllers and this
    # cannot be calibrated from any existing data.
    jam_intake_rate: float = 0.08  # P(stuck in the intake mouth) at capture. GUESS
    jam_end_rate: float = 0.08  # P(stuck at the intestine end) at end-of-transit.
    jam_shover_rate: float = 0.08  # P(the shoving ball jams itself after a shove-through).
    # Per-ball recapture refractory: for this many seconds after robot i spits ball b back
    # out, robot i cannot re-capture b. Deterministic (a tick countdown, no RNG); OTHER
    # robots may intake the ball immediately (it is loose fuel to them). 0 disables it.
    recapture_cooldown_s: float = 1.5

    # --- wrist geometry (docs/mechanism_parameters.md §1.1; CAD sweep of all 474 033
    # index_wrist.obj vertices in scripts/mechanism/wrist_envelope.py) ------------------
    # Encoder rotations on the unwrapped axis u = v - 1 if v > 0.5 else v; the raw absolute
    # encoder's [0,1) wrap boundary sits INSIDE the bottom plateau. The rig joint is
    # q = -2*pi*u rad, so u = 0 is the arm horizontal and out, u = 0.338 is 121.7 deg past
    # horizontal (past vertical, onto a rear stop) and u = 0.100 is 36 deg.
    wrist_u_bottom: float = 0.005  # rot, MEASURED rest position ON the hard stop. The
    #                                COMMANDED WristRaiseLocation.BOTTOM is 0.000; the arm
    #                                rests at 0.005, so no u == 0 test ever fires.
    wrist_u_mid: float = 0.100  # rot, Aug 2026 setpoint. Moved 0.17 -> 0.15 -> 0.10 this
    #                             season, so it is a randomization axis, not a constant.
    wrist_u_top: float = 0.338  # rot
    wrist_u_hard_stop: float = 0.3533  # rot, rig joint limit -2.22 rad. Do NOT clamp
    #                                    commands here -- a TOP command would read 4% short.
    wrist_u_trench_safe: float = 0.175  # rot; the CAD sweep puts the wrist AABB top at
    #                                     exactly the 0.5652 m trench ceiling here. NOT
    #                                     monotonic in u: the worst fouling pose is 0.282
    #                                     (-49 mm), so an ABORTED raise fouls harder than a
    #                                     completed one.
    wrist_tolerance_rot: float = 0.0139  # rot = IntakeConstants.kTolerance 5 deg

    # --- wrist dynamics (docs/mechanism_parameters.md §1.2) ----------------------------
    # THE wrist model is scripts/mechanism/wrist_model.py, validated against 10 measured
    # transits (8 of 10 durations within 6%, worst 13%). Two earlier parameterisations -- a
    # first-order hand-tune (rate_up 0.16 / rate_down 0.40 / dead time 0.09) and
    # IntakeParams' 10-90% RISE times -- are WITHDRAWN: they disagreed by 2.1x on down-rate
    # and both fed the trench safety constant. Randomize THESE parameters (see
    # DomainRandomization.wrist_*), never the transit times they produce.
    wrist_deadband_rot: float = 0.0064  # rot,     MEASURED (motion ceases at |e| ~ 0.006)
    wrist_k_up: float = 1.99  # 1/s,               fitted
    wrist_k_down: float = 3.91  # 1/s,             fitted (4.0 read off the omega-vs-error table)
    wrist_w_up0: float = 0.2214  # rot/s,          MEASURED, w_up(u) = w_up0 - w_up1*cos(2*pi*u)
    wrist_w_up1: float = 0.0797  # rot/s,          MEASURED gravity term of the same fit
    wrist_w_down_cap: float = 0.845  # rot/s,      MEASURED from a SINGLE trace
    #                                              (REV_20260328_231856 t=46.73 s) -- the
    #                                              weakest number in the mechanism set, and
    #                                              it is what sets T_down.
    wrist_a_down0: float = 2.91  # rot/s^2,        fitted
    wrist_a_down1: float = 0.27  # rot/s^2,        fitted, poorly constrained (+/-270%)
    wrist_a_up: float = 1.20  # rot/s^2,           fitted
    wrist_a_brake: float = 2.40  # rot/s^2,        MEASURED 2.96 in the braking phase
    wrist_tau_s: float = 0.043  # s,               fitted rate-loop lag
    wrist_deadtime_s: float = 0.05  # s,           MEASURED (applied output steps ~0.06 s
    #                                              before motion; 0.02-0.10 across traces)
    wrist_u_ceiling: float = 0.3385  # rot, the fitted model's travel ceiling. Below
    #                                  wrist_u_hard_stop because no measured transit ever
    #                                  went past 0.3376; the rig stop is where the arm ends,
    #                                  this is where the identification stops being evidence.
    wrist_current_limit_a: float = 20.0  # A, robot code, CONFIRMED ACTIVE: 48-54% of
    #                                      BOTTOM->MIDDLE samples sit at 20-22 A with a
    #                                      commanded duty of only 0.12-0.13, i.e. every
    #                                      raise is clamped by this limit.
    wrist_kff_v: float = 0.2  # V, IntakeSubsystem's 0.2*cos(theta) gravity feedforward.
    # Hold currents, MEASURED off the March .revlog stream (CAN 34, commanded stationary).
    # BOTTOM and TOP both rest on a hard stop that carries the gravity torque, which is why
    # they draw almost nothing while MIDDLE -- held in free space at 36 deg -- draws 9.5 A.
    wrist_hold_i_bottom_a: float = 0.3
    wrist_hold_i_mid_a: float = 9.5
    wrist_hold_i_top_a: float = 2.6

    # --- trench shield (docs/intake_damage_and_trench.md §4.2) -------------------------
    # SAFETY CONSTANT and a DESIGN MAXIMUM, not an observation: the worst measured
    # command->u_safe crossing is 0.66 s (n=29, March revlogs at 100 Hz) and the worst the
    # model produces is 0.690 s, leaving 9-14% design margin. An earlier 0.513 s came from
    # n=6 in one August log and was NOT a maximum. T_down is a FUNCTION of wrist_u_mid --
    # recompute it from the model per episode whenever that is randomized rather than
    # trusting this constant (pwrdrive.dynamics.wrist.time_to_cross does it).
    wrist_t_lower_to_safe: float = 0.75  # s
    trench_shield_enabled: bool = True
    trench_shield_t_lat: float = 0.06  # s, 25 Hz policy tick + 50 Hz supervisor tick
    trench_shield_margin: float = 0.65  # m = 0.30 base + 0.35 localiser-jump p99.9
    trench_shield_brake: float = 4.0  # m/s^2 the FORCED-BRAKE supervisor guarantees.
    #                                   0.0 recovers the velocity-only bound (NOT sound).
    trench_shield_inflate: float = 0.462  # m, intake circumradius at TOP. The conservative
    #                                       alternative is 0.6466, the bumper half-diagonal.
    trench_shield_forced_target: str = "BOTTOM"  # NOT MIDDLE: the descent decelerates into
    #                                              its target, so a MIDDLE target makes the
    #                                              safety constant depend on a setpoint that
    #                                              has moved three times this season.
    trench_shield_pose_max_cov: float = 0.30  # m, sqrt(tr(P)) gate on the raise
    trench_shield_pose_max_age: float = 0.25  # s
    trench_shield_jump_thresh: float = 0.35  # m, single-update pose step that trips the gate
    trench_shield_jump_hold: float = 0.50  # s the gate stays tripped after a jump

    # Intake-impact detection (deliverable 7 — a future-RL signal, no damage modeling). When
    # a robot's intake is deployed (wrist down), a contact from ANOTHER robot impinging on
    # the intake region (the front face, ahead of the bumper) with normal impulse above the
    # threshold emits an INTAKE_IMPACT event + bumps the victim's cumulative counter.
    # DEPRECATED, kept for schema stability; nothing reads it. 200 N cannot separate free
    # contact from damage: a robot merely leaning on a wall sustains mu*m*g = 1.2*57*9.81
    # = 671 N, 3.4x the threshold, so a force gate fires continuously on exactly the
    # contact that has to be free. The gate is now the CLOSING SPEED below.
    impact_min_force: float = 200.0  # N, DEPRECATED -- see impact_v_free / impact_j_ref
    # DERIVED: set just above IntakeConfig.capture_v_good = 1.1 so the whole useful
    # intaking approach band is free by construction. Retune both together or neither.
    impact_v_free: float = 1.2  # m/s closing speed below which a contact is free
    # GUESS: no log measures where the intake breaks. The closing speed of a square hit on a wall
    # that destroys a whole intake; slower ones above impact_v_free add up. Set to one break in 12
    # full matches, for "about once a competition" and an ASSUMED 12 matches in one, with the
    # scripted drivers at strength 0.5 (docs/intake_damage_and_trench.md 3.6).
    impact_v_break: float = 2.85  # m/s
    # Only read with `match.rules = "old"`, which reads the force of a tick's last physics step.
    impact_v_ref: float = 3.0
    impact_j_ref: float = 171.0
    # How far ahead of the robot's forward bumper face (local +x) the "intake region" reaches;
    # a robot-on-robot contact whose point is within this band in front of the victim (and
    # roughly within the bumper width) is an intake-region hit. 0 disables the front-band gate
    # (any robot-on-robot contact on a deployed-intake robot counts).
    impact_front_band: float = 0.25  # m ahead of the bumper face

    # --- Deployed intake vs the BUMP (sim.py _jack_severity, docs/bump_terrain.md) -----
    # VERBAL-REPORT (team lead, 2026-08): they cross at MIDDLE or TOP; BOTTOM "probably
    # damages the intake, especially the landing impact"; the arm is destroyed "about once
    # a comp" and they cannot afford more. The calibration target is therefore a RATE, and
    # this states it directly rather than backing it out of a guessed break speed: one
    # write-off per competition over an ASSUMED handful of BOTTOM crossings per competition
    # (they raise first, so a BOTTOM crossing is a mistake, not a manoeuvre). One sentence
    # from Adam about how often the arm really gets dragged over a bump replaces it.
    bump_strikes_to_destroy: float = 6.0
    # DERIVED from this model: the unit `bump_strikes_to_destroy` counts, the normal impulse of
    # one full-command crossing at BOTTOM on the bump of rebuilt_2026.toml with the old intake.
    # On the corrected bump our intake takes 25 N.s at a 3.5 m/s command and 124 at 1.0
    # (scripts/sim/bump_census.py --intake --field 2026_v2). Summed over every physics step, as
    # the new rules do, a crossing at 3.5 is about 54: six leave the arm at 1.0, give or take 0.05.
    bump_strike_j_ref: float = 60.0  # N.s


class ShootingConfig(BaseModel):
    """Launch geometry and the HUB target (core/shooting.py, core/ballistics.py).

    The ball leaves the muzzle in the direction the turret is actually pointing and flies a
    real arc; there is no validity gate here beyond the two mechanism gates in
    ContinuousShooter.java, which live in `ShooterConfig`. G407 (bumpers in the own
    ALLIANCE ZONE) is applied as a SCORING rule, and as a foul (`core/fouls.py`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    policy: ShotPolicy = ShotPolicy.REFUSE
    # Manual-fire gate. The REAL robot has no shoot button and no hopper: a ball intaked
    # flows through the "intestine" and leaves out the turret as soon as the indexer feeds.
    # `manual_fire=false` (default) ignores `Controls.shoot` entirely; `manual_fire=true`
    # makes a ball that finishes transit wait for it (a policy seam the robot does not
    # have). `Controls.shoot` is retained for schema stability regardless.
    manual_fire: bool = False
    # The robot that launches at its hub only from its own zone (G407) and anywhere else only passes
    # to its own side: a ball that would do neither is held. An illegal launch by it is a foul,
    # whatever `policy` says. None: nobody.
    legal_robot: int | None = Field(default=None, ge=0)
    # A per-robot ceiling with NO counterpart in the robot code. The real cadence is set by
    # the mechanism: a ball has to travel one queue pitch to reach the muzzle, and the wheels
    # have to climb back through the 12.7% dip the last ball cost before IsSpunUp reopens the
    # feed — together about 5 launches/s. At the old default of 4.0 this limiter was BINDING
    # (a flat 12-tick gap where the mechanism wanted 7 to 10), so the throughput a driver saw
    # was this number rather than the robot. It is kept only to catch a pathological loop.
    fire_rate: float = 12.0  # balls/s per robot
    # Turret PIVOT in the robot frame (x forward, z up from body center), read off the CAD:
    # assets/build/robot/manifest.json groups.turret.attachment_transform_zup puts the rig
    # joint at (-0.004719, 0.007431, 0.341776) in the mesh-root frame, and the mesh root
    # carries MESH_YAW = +90 deg, so R_z(90) takes that to (-0.007431, -0.004719) — the
    # turret sits essentially on the robot's centreline. z is relative to the body centre at
    # robot_height/2 = 0.25 m, and 0.397 m is the mid-height of the Deflector's CAD bbox
    # (world z 0.302..0.491), which is where the ball leaves.
    turret_offset: tuple[float, float, float] = (-0.007431, -0.004719, 0.147)
    # How far out along the pointing direction the muzzle sits from the pivot: the
    # Deflector's own CAD bbox half-extent (0.128 m), so the ball leaves the hood, not the
    # axle, and the release point swings as the turret slews.
    muzzle_radius: float = 0.128
    # Empirical time-of-flight model, ShooterConstants.DistanceFromTargetToTime, by which the
    # robot code on main leads a moving target. The ball simulated here is in the air for less
    # (LAUNCH_ELEVATION is assumed), so nothing aims by it: see core/aiming.py.
    flight_a: float = 0.295  # s/m
    flight_b: float = 0.433  # s
    # HUB top opening, manual p22/p46: 41.7 in across, centred 72 in off the carpet. FUEL
    # scores when it passes down through it and the sensor array beneath.
    hub_opening_z: float = 1.8288  # m
    opening_radius: float = 0.52959  # m
    # Height at which a shot that is NOT going in is handed back to the physics engine, so
    # it lands, bounces and rolls for real. Above the 0.5 m robot box so a ball can also
    # come down on top of a robot.
    handoff_z: float = 0.6


class ShooterConfig(BaseModel):
    """Flywheel + turret dynamics and the physical shot-accuracy terms (core/shooter.py).

    Values are from `docs/mechanism_parameters.md` §3 (shooter, 75 measured spin-ups) and
    §4 (turret), with that document's provenance grading carried into the comments. Every
    ASSUMED value carries GUESS, as its §0 requires.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    # False restores the pre-fix behaviour: a position-legal shot always fires and always
    # scores, with no flywheel or turret state anywhere. Kept as the ablation control for
    # sim-to-real experiments that need the old outcome model.
    enabled: bool = True
    # Start each episode with the wheels at speed and the turret already on the hub — the
    # shooter as it is after the driver has been holding the arm switch through the pre-match
    # countdown. False starts both mechanisms at rest, so the first shot waits out a spin-up.
    start_ready: bool = True

    # --- flywheel ----------------------------------------------------------------------
    # Setpoint model: the robot's own regression, MEASURED but over a 1.047-4.436 m band
    # with zero shots beyond 5 m (mechanism_parameters.md §3).
    rpm_per_m: float = 135.0
    rpm_intercept: float = 1928.0
    min_rpm: float = 1500.0  # 25 rps, ShooterConstants min velocity
    max_rpm: float = 3000.0  # 50 rps, max velocity
    base_rpm: float = 1500.0  # 25 rps idle when the path is empty (RobotContainer.java:242)
    ramp_rpm_per_s: float = 5813.0  # MEASURED over 75 spin-ups (p10-p90 5619-6406)
    spinup_tau: float = 0.099  # s, MEASURED first-order tail; t95 0.44 s / t99 0.60 s
    coast_decay: float = 0.197  # 1/s, MEASURED free-coast viscous decay (both wheels COAST)
    # MEASURED per-ball speed loss, identical at 1500 and 2500 RPM -- a fraction, not an
    # inertia (the derived 0.0033 kg.m^2 inherits an unknown ball exit velocity).
    ball_speed_loss: float = 0.127
    follower_loss_ratio: float = 1.18  # MEASURED: follower dips 18% deeper (318 vs 270 RPM)
    spunup_band_rpm: float = 60.0  # robot code: BOTH wheels within 1 rps of setpoint

    # --- turret ------------------------------------------------------------------------
    max_rate: float = 4.0  # rad/s, TurretConstants kMaxVelocity
    # DERIVED from the MEASURED 1.66 deg per rad/s of chassis yaw: that is the steady-state
    # ramp-tracking error of a first-order tracker with this time constant. CONTESTED 1.7x --
    # the other log gives 0.97 deg/rad/s (track_tau 0.0169), which moves the maximum firing
    # chassis yaw from 2.8 to 4.7 rad/s. The single most contested number in the mechanism set.
    track_tau: float = 0.02897  # s
    # DERIVED: ContinuousShooter feeds only when getAimTimeLeftMs() <= 20 ms, and aim time is
    # |error| / kMaxVelocity -- so the gate is 0.020 * 4.0 = 0.08 rad = 4.584 deg.
    aim_tolerance: float = 0.08  # rad
    # Park the turret forward when the robot holds no fuel. The real ContinuousAimCommand
    # tracks whether or not there is a ball; parking is a sim display convention (it is what
    # makes "is this robot loaded" readable at a glance in the top-down view).
    park_when_empty: bool = True

    # There are no shot-accuracy parameters. A shot misses because of where the turret was
    # pointing, how fast the wheels were actually turning and how fast the chassis was
    # moving when the ball left — all of which are already modelled above, and all of which
    # show up in the ball's own trajectory. The Gaussian p_hit/sigma_* model that used to
    # live here was four GUESSes standing in for geometry the sim can just do.


class OurShooterConfig(_OurPart):
    """What our robot's shooter does differently from ShootingConfig's and ShooterConfig's, measured
    from its code, logs, CAD and match video. `enabled = false` restores the common one."""

    turret_offset: tuple[float, float, float] = (-0.007431, -0.004719, 0.250)  # 0.50 m high
    muzzle_radius: float = 0.02  # m ahead of the turret's axis
    max_rate: float = Field(default=30.0, gt=0.0)  # rad/s; logs show 14 to 38
    max_accel: float = Field(default=170.0, gt=0.0)  # rad/s^2; 172 deg took 0.22 s
    ball_speed_loss: float = 0.124
    # The robot code of CalGames checks the wheels' speed once and then feeds on; the turret's aim
    # it checks for every ball.
    spinup_check: SpinupCheck = SpinupCheck.BURST


class RecirculationConfig(BaseModel):
    """HUB recirculation (DESIGN §3.6 / manual p23). A ball that reaches the hub waits a
    processing delay, then re-enters IN_PLAY ejected from one of the 4 HUB base exits
    (seeded uniform pick) into the NEUTRAL ZONE with a small seeded exit velocity. Missed
    shots (arriving at an inactive hub) still recirculate -- the ball physically went in."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    processing_delay: float = 1.5  # s from arrival to recirculation exit
    exit_speed: float = 1.2  # m/s nominal exit speed into the neutral zone
    exit_speed_jitter: float = 0.4  # m/s max |uniform| speed jitter
    exit_lateral_jitter: float = 0.3  # m/s max |uniform| lateral jitter
    # The 4 base exits sit at the hub face midpoints, offset from the hub center toward the
    # neutral zone; the exact offset is derived from hub geometry at build time.
    exit_inset: float = 0.05  # m beyond the hub half-extent for the exit spawn point


class ChuteConfig(BaseModel):
    """Scripted human-player chute policy (DESIGN §3.6, task deliverable 4). While a chute
    is non-empty and an alliance robot is within `trigger_radius` of that outpost, one ball
    is fed onto the field every `release_interval` seconds (seeded release velocity in
    fuel.release_chute)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    trigger_radius: float = 3.0  # m; alliance robot within this of the outpost triggers feed
    release_interval: float = 1.0  # s between chute releases while triggered


class MatchRules(StrEnum):
    """`old`: the match as it was played before the 2026 manual's robot fouls were added. Recordings
    from then need it: no pause after AUTO, the hub's warning after it went off, the zone line at
    the middle of its tape, one foul for a robot across the centre line and none between robots, and
    a destroyed intake that goes on working."""

    MANUAL = "manual"
    OLD = "old"


class MatchConfig(BaseModel):
    """Match FSM + gating settings (DESIGN §3.7, §4)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_tier: EventTierName = EventTierName.REGIONAL_DISTRICT
    # PRE_MATCH gating (DESIGN §4 / task deliverable 2). `practice_mode` = the match does
    # not run until the user starts it (M key / --auto-start); free driving is allowed in
    # PRE_MATCH. When False, the match starts automatically at reset (tick 0 = AUTO).
    practice_mode: bool = True
    # False = every robot is disabled until the match starts, as on a real field. True = the
    # driver may drive freely in PRE_MATCH. `pwrdrive run --practice` forces it True.
    # Left out of a dump while True, so the config in a default session's header is unchanged.
    practice_drive: bool = Field(default=True, exclude_if=bool)
    # AUTO-period human lockout (DESIGN §4). The REAL field's only requirement is that no
    # HUMAN input drives a robot during AUTO — in this sandbox the human IS the point, so
    # the default is False: a human-teleop robot may be driven through AUTO (its input
    # simply replaces its auton; robots with scripted/idle teleop still run their auton).
    # True = FMS-parity behavior: every robot runs its `auton` routine through AUTO and
    # human input is locked out until TELEOP (the banner shows the countdown).
    strict_auto_lockout: bool = False
    rules: MatchRules = MatchRules.MANUAL
    # The fouls of core/fouls.py. Off, nobody is penalised; `rules = "old"` has its own.
    fouls: bool = True


class OthersConfig(BaseModel):
    """Who drives the robots no person does (`pwrdrive/others`).

    0 leaves that to each robot's `control`: "scripted" shoots what it starts with and soon stands
    still, "idle" stands still. Above that, up to 1, both have a role and a driver about this good;
    0.5 is an ordinary qualification match."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    strength: float = Field(default=0.0, ge=0.0, le=1.0)


class HandicapsConfig(BaseModel):
    """How a real robot falls short of the simulated one, whoever drives it. Only `core.sim.Sim`
    reads this. Our shooting rate is `our_intake.turret_feed`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # The spread of the shots of every robot, in units of `core.shooter.SPREAD`.
    scatter: float = Field(default=0.0, ge=0.0, le=5.0)
    # The robots with our intake: the share of balls that bounce off it, and the control ticks of
    # 20 ms from a command for the chassis to the wheels. None: as `robot_params` or `dr` has it.
    refuse: float = Field(default=0.0, ge=0.0, le=1.0)
    delay_ticks: int | None = Field(default=None, ge=1, le=15)


class RobotEntry(BaseModel):
    """Per-robot config entry: control source + alliance (DESIGN §7).

    Human robots may bind a physical controller slot via `pad` (``"pad0"``..``"pad4"``),
    mirroring the DESIGN §4 ``human:pad<n>`` binding. With ``control = "human"`` and no
    ``pad``, the first such robot gets the keyboard (dev/fallback source). A ``pad`` slot
    whose controller is unplugged falls the robot back to idle until the pad returns
    (handled by the app's ControllerManager).

    ``control`` is the robot's TELEOP source; ``auton`` is the (separate) AUTO-period
    source that runs during the autonomous window regardless of ``control`` (DESIGN §4:
    every robot runs an auton in AUTO, then the driver takes over at TELEOP). ``auton`` is
    ``"scripted:<name>"`` (a routine in ``control/scripted.py``, default ``auton_shoot``)
    or ``"idle"`` (opt out: the robot stands still through AUTO). This is why a human robot
    no longer freezes for the first 20 s — it runs its auton, then hands off to the driver.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    alliance: Alliance = Alliance.BLUE
    control: ControlSource = ControlSource.IDLE
    # AUTO-period source (DESIGN §4). "scripted:<name>" runs the named routine from
    # control/scripted.py during AUTO; "idle" stands still. Default: the auton_shoot
    # routine (fires preloads from the ROBOT STARTING LINE) for EVERY robot.
    auton: str = "scripted:auton_shoot"
    # HID controller slot for a human robot, e.g. "pad0". None -> keyboard fallback.
    pad: str | None = None
    # initial 2D pose (x, y, yaw) in the WPILib blue-origin frame; None -> auto stagger.
    start_pose: tuple[float, float, float] | None = None
    # Instantiate the 4 perspective camera feeds for this robot (DESIGN §5, step 5).
    # Only robots with cameras=true get camera MJCF elements + a FeedRenderer; the
    # default is robot0 only (see Config.resolved_camera_robots). None here means
    # "unset" -> the default policy applies; an explicit True/False overrides it.
    cameras: bool | None = None
    # Whether balls may wait inside. Ours has no hopper: what it takes in goes through and is shot,
    # so Controls.shoot cannot hold a ball back, only stop more from coming in, and as many balls
    # are inside as fit in the path. None: false for those `our_intake.robot` names, else true.
    stores_balls: bool | None = None

    @property
    def pad_slot(self) -> int | None:
        """The N in ``pad<N>`` for a human-controller binding, or None."""
        if self.pad is None:
            return None
        s = self.pad.strip().lower()
        if s.startswith("pad") and s[3:].isdigit():
            return int(s[3:])
        raise ValueError(f"invalid pad binding {self.pad!r}; expected 'pad<N>'")

    @property
    def auton_is_idle(self) -> bool:
        """True when this robot opts out of running an auton (stands still in AUTO)."""
        return self.auton.strip().lower() == "idle"

    @property
    def auton_routine(self) -> str | None:
        """The scripted-routine name from ``"scripted:<name>"``, or None for ``"idle"``."""
        s = self.auton.strip()
        if s.lower() == "idle":
            return None
        if s.lower().startswith("scripted:"):
            return s.split(":", 1)[1].strip()
        raise ValueError(
            f"robot {self.name!r} has invalid auton {self.auton!r}; expected "
            "'scripted:<name>' or 'idle'"
        )

    @model_validator(mode="after")
    def _validate_pad(self) -> RobotEntry:
        if self.pad is not None:
            if self.control != ControlSource.HUMAN:
                raise ValueError(
                    f"robot {self.name!r} binds {self.pad!r} but control is "
                    f"{self.control.value!r} (pad requires control = 'human')"
                )
            # Raises on a malformed slot string.
            _ = self.pad_slot
        # Raises on a malformed auton string ("scripted:<name>" or "idle").
        _ = self.auton_routine
        return self


class Lighting(BaseModel):
    """How the field is lit.

    ``overhead`` puts a grid of fixed downward fixtures over the field, the way an FRC
    venue's high bays light it: shading is then a property of the world, so a surface
    keeps its brightness as a camera moves past it. ``headlight`` is MuJoCo's default
    camera-attached lamp — every camera carries its own light at the lens, so scene
    brightness tracks the camera and nothing casts a shadow. Only ``overhead`` is a
    lighting model the hardware will ever see; ``headlight`` is kept so the old renders
    stay reproducible.

    MuJoCo's renderer uses at most 8 lights no matter how many the model declares
    (measured: a 12- and a 16-fixture grid render identically to the brightest 8), so
    ``cols * rows`` must not exceed 8.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: Literal["overhead", "headlight"] = "overhead"
    cols: int = 4
    rows: int = 2
    height: float = 9.0  # m above the carpet; arena high-bay height
    # Per-fixture diffuse. MuJoCo point lights default to no distance attenuation, so
    # every fixture lights every point and the total irradiance is ~5.5x one fixture:
    # 0.12 is what keeps a white field panel off the 255 rail. Measured over 20 onboard
    # frames: 0% of pixels clipped and 0% crushed to black, against 0.59% and 0.22% under
    # the headlight. Raising it to 0.30 clips 10% of pixels, and clipping a saturated
    # colour distorts its hue enough to move a chroma threshold (it flipped the fuel
    # detector's yellow gate on the depot floor).
    diffuse: float = 0.12
    ambient: float = 0.25  # bounce fill, so shadowed carpet is dim rather than black
    # Shadows are physically right and, at this rig, not worth their price. Cost is
    # +21 ms/frame per CASTING light at 800x600 and flat in `shadowsize` (1024, 2048 and
    # 4096 all measure the same) — it is an extra geometry pass, not a fill cost. What it
    # buys is small, because a venue lit by eight fixtures has eight overlapping soft
    # shadows and no dark one: blocking one fixture of eight leaves the ambient floor and
    # the other seven. Measured carpet luminance beside a robot, 68.3 unshadowed against
    # 68.0 with one caster (0.4%) and 61.9 with all eight (9%); deep under the hub
    # overhang, 23.6 / 23.4 / 17.8 (25% at eight casters). Eight casters is 184 ms/frame,
    # 11.6x the 15.7 ms base, against a perception budget that is already ~99% of the
    # step. Turn it on for offline work — domain-randomisation datasets, shadow-
    # robustness studies — where the frame rate does not matter.
    shadows: bool = False
    shadow_casters: int = 8  # how many of the fixtures cast; the rest are fill
    shadowsize: int = 2048  # per-light shadow map edge, px

    @model_validator(mode="after")
    def _check(self) -> Lighting:
        if self.mode == "overhead" and self.cols * self.rows > 8:
            raise ValueError(
                f"lighting asks for {self.cols}x{self.rows} fixtures; MuJoCo renders at "
                "most 8 lights, so the extras would be silently dropped"
            )
        if self.shadow_casters > self.cols * self.rows:
            raise ValueError(
                f"{self.shadow_casters} shadow casters but only "
                f"{self.cols * self.rows} fixtures"
            )
        return self


class RenderConfig(BaseModel):
    """Top-down + camera-feed renderer settings (DESIGN §5)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    width: int = 1600
    height: int = 900
    fps: int = 60
    margin: float = 0.5  # m of border around the field in the ortho view
    # Visual meshes (build step 5): real converted CAD meshes over the collision
    # primitives (field visual-only geoms + robot chassis/bumper/joint meshes). When
    # False the sim renders the primitive boxes only (steps 1-4 look), which is faster
    # and needs no built assets. This CODE DEFAULT stays False so headless/CI and the
    # sim core never require the CAD build. The `pwrdrive run` app then AUTO-DETECTS: when
    # a config leaves this UNSET, it flips meshes (and thus camera feeds) on if the build
    # cache is present, else falls back to primitives with a one-line notice
    # (cli._resolve_meshes). An EXPLICIT value here — true or false — always wins over that
    # auto-detect.
    meshes: bool = False
    # Driver-station view (`pwrdrive run --view driver`): a fixed perspective camera at the
    # centre of the driven robot's alliance station. Both knobs are the human eye, not the
    # field — see pwrdrive/render/driver_view.py for where the values come from.
    driver_eye_height: float = 2.20  # m, eye height on the raised driver-station platform
    driver_hfov_deg: float = 100.0  # horizontal FOV of the driver's frustum
    # Camera feeds (build step 5 deliverable 4-5).
    feeds_on: bool = True  # feed side-panel visible by default (toggle with C)
    feed_fps: int = 24  # offscreen feed render rate, independent of top-down fps
    feed_panel_width: int = 320  # px width of each stacked feed in the side panel
    lighting: Lighting = Field(default_factory=Lighting)


class RobotSightConfig(BaseModel):
    """How our cameras see the other robots for ``/dash/robots`` (pwrdrive/fakerobot/robot_sight).

    There is no recording of a real detector to fit these to. Every value is an ASSUMPTION unless
    it names a source.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 0  # with Config.seed, fixes every draw
    bumpers: Path = _REPO_ROOT / "assets" / "robots" / "bumpers.csv"  # real robots, one per seed

    # HYPOTHETICAL hardware, not on the robot: a fifth camera that looks straight ahead, between the
    # two front ones (`render.cameras.FORWARD_MOUNT`). It shows other robots and, to the
    # strategist, fuel.
    forward_camera: bool = False

    # Detector (pwrdrive/belief/bumpers.py).
    max_range: float = 10.0  # m
    p_max: float = 0.97  # chance of a detection per frame on a bumper that fills the view
    half_strength_px: float = 120.0  # bumper pixels at which the chance is half of p_max
    min_width_px: float = 6.0  # a narrower sliver is never reported
    row_sigma_px: float = 1.0  # RobotDetectorConfig.sigma_v_px
    column_sigma_px: float = 1.5  # belief SensorConfig.pixel_sigma
    pitch_sigma: float = math.radians(0.25)  # RobotDetectorConfig.sigma_pitch_rad
    pose_sigma: float = 0.05  # m, RobotDetectorConfig.pose_sigma
    bearing_sigma: float = 0.006  # rad, camera yaw calibration and lens
    side: float = 0.9144  # m, the bumper side it expects, RobotParams.bumper_length
    side_sigma: float = 0.05  # m, how much bumper sides differ between teams
    hidden_gain: float = 0.45  # centre sigma per metre of bumper that should show and does not
    cut_gain: float = 0.25  # its share across one that the view's edge cuts off; 0: as elsewhere
    time_sigma: float = 0.010  # s, error of the frame's timestamp, felt as relative motion
    heading_min_m: float = 0.30  # visible bumper on one side before its direction is measured
    heading_max_sigma: float = 0.35  # rad, a worse heading is not reported
    heading_floor: float = math.radians(3.0)
    feature_px: float = 12.0  # width of a gap or covered span that tells one side from the others
    colour_px: float = 150.0  # bumper pixels before the colour is read
    p_colour: float = 0.97  # docs/robot_detection.md 24, alliance ID correct
    worn_share: float = 0.2  # of the other robots, picked by seed, wear worn-out bumpers
    worn_strength: float = 0.4  # share of the detection strength a worn-out bumper loses
    worn_colour: float = 0.5  # share of the colour strength it loses

    # Frames.
    frame_ticks: int = 2  # all cameras together every this many control ticks: 25 Hz
    latency: float = 0.060  # s, mean from exposure to a detection
    latency_sigma: float = 0.015
    latency_range: tuple[float, float] = (0.040, 0.100)
    slow_tau: float = 1.5  # s, correlation time of the calibration-like errors
    blackout_rate: float = 0.05  # 1/s per robot and camera: glare, blur, a hand in the way
    blackout_s: tuple[float, float] = (0.2, 1.0)
    lookalike_rate: float = 0.05  # 1/s: a stretch of an alliance-coloured BUMP passes for a robot
    lookalike_s: tuple[float, float] = (0.2, 0.8)

    # Tracker (pwrdrive/fakerobot/robot_tracks.py).
    gate_chi2: float = 11.8  # 3 sigma
    new_density: float = 0.06  # 1/m^2, how readily a detection is taken for an untracked robot
    accel_psd: float = 2.5  # m^2/s^3, how fast another robot's velocity wanders
    coast_tau: float = 0.8  # s, an unseen robot's estimated velocity dies out this fast
    init_vel_sigma: float = 2.0  # m/s, robot_detect.TrackerConfig
    confirm_hits: int = 4  # frames with a detection before a track is listed
    spawn_confidence: float = 0.30  # robot_detect.TrackerConfig: a fainter one starts no track
    tentative_s: float = 0.25  # an unconfirmed track unseen this long is forgotten
    drop_age: float = 2.0  # s unseen, the dashboard owner's number
    drop_sigma: float = 1.5  # m, likewise
    drop_exist: float = 0.1  # existence below which a track that should show and does not is gone
    exist_init: float = 0.45  # belief TrackerConfig.p_exist_init
    exist_gain: float = 0.35  # share of the remaining doubt a detection removes
    exist_tau: float = 2.5  # s, existence fades this fast while nobody can look
    miss_weight: float = 0.08  # how much a miss counts where a robot should have been seen
    # Of a detection's lasting variance, what is left once the filter averages it.
    slow_share: float = Field(0.8, gt=0.0)
    conf_sigma: float = 0.8  # m, position sigma that halves the confidence
    colour_votes: int = 5  # more reads of one colour than the other before the alliance is known
    velocity_sigma: float = 1.5  # m/s, a worse velocity is unknown
    heading_s: float = 0.5  # s, a heading older than this is unknown


class Config(BaseModel):
    """The single resolved config root (DESIGN §7)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 0
    solver: SolverConfig = Field(default_factory=SolverConfig)
    field_file: Path = Field(default_factory=lambda: _DEFAULT_FIELD)
    robot_params: RobotParams = Field(default_factory=RobotParams)
    fuel: FuelConfig = Field(default_factory=FuelConfig)
    intake: IntakeConfig = Field(default_factory=IntakeConfig)
    our_intake: OurIntakeConfig = Field(default_factory=OurIntakeConfig)
    mechanism: MechanismConfig = Field(default_factory=MechanismConfig)
    shooting: ShootingConfig = Field(default_factory=ShootingConfig)
    shooter: ShooterConfig = Field(default_factory=ShooterConfig)
    our_shooter: OurShooterConfig = Field(default_factory=OurShooterConfig)
    recirculation: RecirculationConfig = Field(default_factory=RecirculationConfig)
    chute: ChuteConfig = Field(default_factory=ChuteConfig)
    match: MatchConfig = Field(default_factory=MatchConfig)
    # Left out of a dump while default, like robot_sight: older recordings have the older drivers.
    others: OthersConfig = Field(
        default_factory=OthersConfig, exclude_if=lambda others: others == OthersConfig()
    )
    handicaps: HandicapsConfig = Field(
        default_factory=HandicapsConfig, exclude_if=lambda h: h == HandicapsConfig()
    )
    robots: tuple[RobotEntry, ...] = (
        RobotEntry(name="robot0", alliance=Alliance.BLUE, control=ControlSource.HUMAN),
    )
    render: RenderConfig = Field(default_factory=RenderConfig)
    controls: ControlsConfig = Field(default_factory=ControlsConfig)
    observation: ObservationConfig = Field(default_factory=ObservationConfig)
    dr: DomainRandomization = Field(default_factory=DomainRandomization)
    # Left out of a dump while default, so the config in a default session's header is unchanged.
    robot_sight: RobotSightConfig = Field(
        default_factory=RobotSightConfig, exclude_if=lambda sight: sight == RobotSightConfig()
    )

    @property
    def breaking_hit(self) -> tuple[float, float]:
        """(m/s, N.s) of a hit that destroys a whole intake."""
        m = self.mechanism
        if self.match.rules is MatchRules.OLD:
            return m.impact_v_ref, m.impact_j_ref
        return m.impact_v_break, self.robot_params.mass * m.impact_v_break

    @property
    def num_robots(self) -> int:
        return len(self.robots)

    def stores_balls(self, robot: int) -> bool:
        own = self.robots[robot].stores_balls
        return robot not in self.our_intake.robots if own is None else own

    @property
    def in_transit(self) -> int:
        """Balls that fit in the path nose to tail: 5 in 0.749 m."""
        points = self.mechanism.path_points
        length = sum(math.dist(a, b) for a, b in itertools.pairwise(points))
        return int(length / self.fuel.diameter) + 1

    def has_our_intake(self, robot: int) -> bool:
        return self.our_intake.on(robot) and not self.stores_balls(robot)

    def path_limit(self, robot: int) -> int:
        return self.mechanism.path_capacity if self.stores_balls(robot) else self.in_transit

    def launch(self, robot: int) -> ShootingConfig | OurShooterConfig:
        """Where a robot's balls leave it: `turret_offset` and `muzzle_radius`."""
        return self.our_shooter if self.our_shooter.on(robot) else self.shooting

    def feed_times(self, robot: int) -> tuple[float, float]:
        """(s a ball on its own takes from the intake to the launch, s between two that queue)."""
        d, m, c = self.fuel.diameter, self.mechanism, self.our_intake
        span = lambda points: sum(math.dist(a, b) for a, b in itertools.pairwise(points))  # noqa: E731
        feed = span(m.path_points) / m.transit_time
        if not c.on(robot):
            return m.transit_time, d / feed
        feed = c.turret_feed or feed
        return (span(c.lane_points) - d) / c.lane_speed + d / feed, d / feed

    @property
    def effective_preload(self) -> int:
        """Balls actually preloaded into each robot's flow-through path at reset.

        The manual's 8-ball ceiling is a RULES limit, not our ability: the real robot has
        no hopper and can only hold a few balls in the intestine, so the preload is clamped
        to ``mechanism.path_capacity`` (mechanism rebuild, Adam's spec). Any config preload
        beyond the path capacity is simply not loaded — those balls stage in the neutral
        zone per the normal staging rules."""
        return min(self.fuel.preload, self.mechanism.path_capacity)

    @property
    def camera_robots(self) -> tuple[int, ...]:
        """Robot indices that get the 4 perspective camera feeds (DESIGN §5, step 5).

        Policy: a robot with an explicit ``cameras`` flag honors it; robots left unset
        default to cameras only on robot0 (the human/primary robot) — unless some robot
        explicitly opted in, in which case unset robots default off (no implicit robot0)."""
        explicit = [i for i, r in enumerate(self.robots) if r.cameras is True]
        if explicit:
            return tuple(explicit)
        # No explicit opt-in: robot0 by default (if it did not explicitly opt out).
        if self.robots and self.robots[0].cameras is not False:
            return (0,)
        return ()

    @model_validator(mode="after")
    def _validate_domain(self) -> Config:
        """The pack-resistance range must stay inside the explicit update's stability bound.

        The bus is relaxed toward V_oc - r_pack*draw with alpha = dt/tau each substep, and
        whenever the velocity loop is railed at the bus the substep's bus error returns with
        gain -4*r_pack/motor_resistance (drivetrain._drive_force). That iteration diverges
        unless alpha*(1 + 4*r_pack/motor_resistance) < 2. A randomized r_pack that crosses
        the bound gives a 250 Hz bus limit cycle, which reads as a plausible-looking speed
        ceiling rather than as an error -- so it is rejected at config time, not debugged
        later."""
        rp = self.robot_params
        dt = self.solver.timestep
        tau = max(rp.battery_tau, dt)
        bound = (2.0 * tau / dt - 1.0) * rp.motor_resistance / 4.0
        worst = max(rp.battery_r_pack, self.dr.battery_r_pack[1] if self.dr.enabled else 0.0)
        if worst >= bound:
            raise ValueError(
                f"battery_r_pack {worst} ohm is at or above the pack update's stability "
                f"bound {bound:.4f} ohm at battery_tau={rp.battery_tau} s, timestep={dt} s "
                "(the bus would limit-cycle at 250 Hz); raise battery_tau or lower r_pack"
            )
        return self

    @model_validator(mode="after")
    def _validate_handicaps(self) -> Config:
        h = self.handicaps
        ours = any(self.our_intake.on(i) for i in range(self.num_robots))
        if (h.refuse or h.delay_ticks) and not ours:
            raise ValueError(
                "handicaps.refuse and handicaps.delay_ticks are for a robot with our intake, and "
                "no robot has it (our_intake.enabled, our_intake.robot)"
            )
        return self

    @model_validator(mode="after")
    def _validate_fuel_budget(self) -> Config:
        f = self.fuel
        # Preload is clamped to the flow-through path capacity at reset (a robot can't hold
        # the manual's 8-ball ceiling); the budget check uses the EFFECTIVE preload so a
        # config declaring preload=8 with path_capacity=3 is legal (5 balls go to neutral).
        eff_preload = min(f.preload, self.mechanism.path_capacity)
        staged = 2 * f.depot_count + 2 * f.chute_count + self.num_robots * eff_preload
        if staged > f.pool_size:
            raise ValueError(
                f"staged fuel ({staged}) exceeds pool_size ({f.pool_size}); "
                "reduce depot/chute/preload counts or grow the pool"
            )
        if f.stage_jitter >= (f.stage_pitch - f.diameter) / 2.0:
            raise ValueError(
                "stage_jitter must be < (stage_pitch - diameter) / 2 or staged balls "
                "can start interpenetrating"
            )
        return self
