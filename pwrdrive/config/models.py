"""Pydantic config models (DESIGN §7).

Defaults live here in code; a checked-in TOML overrides selectively. The resolved
`Config` is immutable for a Sim instance's lifetime (DESIGN §3.2) and is written
verbatim into every session header (DESIGN §6).
"""

from __future__ import annotations

import math
from enum import StrEnum
from pathlib import Path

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
    """What an invalid shot attempt does (DESIGN §3.6). `refuse` = the shot is silently
    dropped (nothing leaves the hopper); `miss_eject` = the ball is ejected as a physical
    miss and, if the invalidity was a G407 alliance-zone violation, a MAJOR foul is
    credited to the opponent (DESIGN §3.7 auto-detected fouls)."""

    REFUSE = "refuse"
    MISS_EJECT = "miss_eject"


class EventTierName(StrEnum):
    """Config-facing mirror of scoring.EventTier (config must not import core). Mapped to
    the core enum by the Sim at construction. Selects the Table 6-5 RP threshold row."""

    REGIONAL_DISTRICT = "regional_district"
    DISTRICT_CHAMP = "district_champ"
    CHAMPIONSHIP = "championship"


class StickLayout(StrEnum):
    """Gamepad stick assignment (DESIGN §4). FRC 4765's real driver layout is LEFT stick =
    rotation, RIGHT stick = translation (the FlightModule flight-stick convention), so that
    is the default. ``standard`` is the more common sim/game layout (LEFT translate, RIGHT
    rotate) for drivers who prefer it."""

    FRC4765 = "4765"  # RIGHT stick translate, LEFT stick X rotate (the real 4765 layout).
    STANDARD = "standard"  # LEFT stick translate, RIGHT stick X rotate.


class ControlsConfig(BaseModel):
    """Driver control settings (DESIGN §4). Stick layout for gamepad sources; the keyboard +
    mechanism controls (SPACE intake, X unclog) are fixed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Gamepad stick layout. Default matches the REAL FRC 4765 robot (LEFT = rotate,
    # RIGHT = translate). Flip to ``standard`` for LEFT = translate, RIGHT = rotate.
    stick_layout: StickLayout = StickLayout.FRC4765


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
    kp_linear: float = 1600.0
    kp_angular: float = 400.0  # N·m per (rad/s) error


class RobotParams(BaseModel):
    """Physical + kinematic robot parameters (DESIGN §3.4, §3.5). Mass 57 kg default;
    PathPlanner's 100.089 kg believed wrong (available as override). Command envelope
    from SwerveConstants (robot_code.md §1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mass: float = 57.0  # kg (competition robot + battery + bumpers)
    moi: float = 4.0  # kg·m² about z (box-consistent with 57 kg × 0.5842 m frame)
    frame: float = 0.5842  # m, drive base width == length (square)
    bumper_length: float = 0.9144  # m, bumper box footprint x (frame + bumper thickness)
    bumper_width: float = 0.9144  # m, bumper box footprint y
    bumper_z_lo: float = 0.0635  # BUMPER ZONE low, 2.5 in
    bumper_z_hi: float = 0.14605  # BUMPER ZONE high, 5.75 in
    robot_height: float = 0.5  # m, superstructure box top (< 0.565 trench clearance)

    # Command envelope (SwerveConstants, robot_code.md §1)
    max_vel: float = 3.5  # m/s
    max_accel: float = 4.0  # m/s²
    max_omega: float = math.pi  # rad/s
    max_alpha: float = math.pi  # rad/s²
    # Braking envelope (drive-feel fix). The robot-code slew limit (max_accel 4.0) is an
    # ACCELERATION ramp; a swerve DECELERATES much harder — on key release the wheels bite
    # and the drive brakes at up to mu*g ~= 11.8 m/s². Using 4.0 symmetric made stops read
    # as coasting (1.8 m glide from full speed). max_decel applies to the component of a
    # command change that OPPOSES the current commanded velocity (release, reversal, and
    # proportionally for direction changes); pure speed-up stays on max_accel. 10.0 ~=
    # 0.85 mu*g keeps the velocity tracker under the traction cap with ~15% force
    # headroom (57 kg x 10 = 570 N vs the 671 N mu*m*g cap — no cap chatter), and lands
    # the measured full-speed release-stop at ~0.79 m / ~0.44 s (feel target 0.6-0.8 m,
    # ~0.4 s; see scripts/feel_check.py). max_alpha_decel is the angular analog, scaled
    # 2.5x max_alpha exactly like max_decel/max_accel.
    max_decel: float = 10.0  # m/s², braking envelope (see above)
    # Angular braking envelope (drive-feel fix, cold-start review). The old 7.85 (2.5*pi,
    # the same 2.5x ratio as max_decel/max_accel) made rotation COAST ~40 deg after a Q/E
    # release while translation stopped in ~0.6 m: the ramp-limited commanded omega only
    # used ~11% of the available angular braking authority (torque cap / moi ~= 69 rad/s^2),
    # so the tracker never got a big enough commanded-vs-measured error to brake hard. A
    # symmetric feel wants rotation to shed speed on release as crisply as translation does.
    # 15.7 (= 5*pi) rides the commanded ramp down ~2x faster: full-speed (pi rad/s) release
    # coasts ~23 deg over ~0.24 s (was ~40 deg / ~0.42 s), matching translation's crisp
    # release while still using only ~23% of the torque-cap authority (no cap chatter, no
    # solver stress). The linear analog max_decel is unchanged.
    max_alpha_decel: float = 15.7  # rad/s² (5 * pi), angular braking envelope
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
    traction_level_floor: float = 0.95  # up_z above which the m*g floor applies
    traction_upright_full: float = 0.95  # up_z at/above which authority is full
    traction_upright_zero: float = 0.85  # up_z at/below which authority is zero
    tipped_drag_mu: float = 0.35  # frame-on-carpet drag coefficient when off wheels

    command_latency_ticks: int = 1  # control-source latency queue depth (DESIGN §3.5)

    gains: DrivetrainGains = Field(default_factory=DrivetrainGains)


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
    stage_pitch: float = 0.16  # m, staging lattice pitch (> diameter)
    stage_jitter: float = 0.004  # m, max |uniform| jitter; must stay < (pitch - d) / 2
    settle_time: float = 0.4  # s of deterministic pre-settle physics inside reset()


class IntakeConfig(BaseModel):
    """Physical intake capture model (DESIGN §3.6). The capture volume is a box in the
    robot frame at the intake mouth; a ball inside it while the intake is deployed +
    running for `dwell_ticks` control ticks passes a seeded per-tick capture roll."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Capture box center/half-extents in the robot frame (x forward, z up from body
    # center; body center sits at robot_height/2 above carpet). Defaults put the box
    # just beyond the front bumper face, hugging the carpet.
    capture_center: tuple[float, float, float] = (0.58, 0.0, -0.175)
    capture_half: tuple[float, float, float] = (0.13, 0.32, 0.10)
    dwell_ticks: int = 3  # 60 ms in the mouth before the first capture roll
    # Per-tick roll probability once dwelled. 0.35 makes capture speed-dependent in a
    # tasteful way: at 2.5 m/s a ball transits the mouth in ~5 ticks -> ~58% capture
    # (fast plowing mostly shoves), while at <= 1 m/s capture is near-certain.
    capture_rate: float = 0.35
    # Task spec: "tunable hopper capacity, default 8+". 12 keeps the default preload
    # (8) legal while leaving headroom so intaking is demonstrable out of the box.
    hopper_capacity: int = 12
    extake_interval_ticks: int = 5  # one ball per interval while extake held (10/s)
    extake_speed: float = 1.5  # m/s nominal ejection speed (robot +x)
    extake_jitter: float = 0.2  # m/s max |uniform| seeded velocity jitter (x and y)


class MechanismConfig(BaseModel):
    """Flow-through game-piece path (the "intestine") — the REAL FRC 4765 mechanism.

    Adam's ground truth: the robot has NO hopper and NO separate shoot control. A captured
    ball enters the flow-through path, transits it, and AUTO-FIRES out the turret. Balls
    occasionally JAM (stuck in the intake mouth, or stuck at the intestine end); a jam
    blocks the path (no auto-fire) until another intaked ball SHOVES the jammed balls
    through in quick succession (with a chance the shover jams itself). Extake (X) is the
    real ``Unclog`` (robot_code.md §8): it reverse-ejects the frontmost ball(s) out the
    intake.

    The FuelState enum keeps its ``HOPPERED`` value for wire/schema stability, but it now
    means "in the robot's flow-through path" (DESIGN §3.6, mechanism rebuild).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Flow-through capacity: intake mouth + intestine + feed. Small + physical (Adam: "we
    # don't have a hopper"). A captured ball is refused when the path is full.
    path_capacity: int = 3
    # Seconds a MOVING ball spends transiting the intestine before it reaches the end and
    # (if the front is clear + fire is legal) AUTO-FIRES. ~0.6 s = a believable feed.
    transit_time: float = 0.6
    # Jam roll rates (seeded, per event). Modest by default so jams are an occasional
    # texture, not a constant nuisance.
    jam_intake_rate: float = 0.08  # P(stuck in the intake mouth) at capture.
    jam_end_rate: float = 0.08  # P(stuck at the intestine end) at end-of-transit.
    jam_shover_rate: float = 0.08  # P(the shoving ball jams itself after a shove-through).
    # Ticks between successive shove-through auto-fires when one intaked ball clears a
    # chain of jammed balls ("shoves both balls through" in quick succession).
    shove_interval_ticks: int = 2
    # What an AUTO-FIRE does when the shot is NOT valid (out of own zone / no LOS / out of
    # range). True (default, mirrors Adam's "immediately shoots"): the ball dribble-ejects
    # low+slow out the turret (rejoins IN_PLAY next to the robot, deterministic pose) — no
    # foul, no flight (the real net blocks an out-of-zone launch; drivers just keep
    # collecting). False: the ball HOLDS at the path end until the shot becomes valid.
    eject_invalid: bool = True
    # Dribble-eject kinematics for an invalid auto-fire (deterministic — a dribble is not a
    # seeded event, keeps the RNG stream tidy). Speed out the turret front, low arc.
    dribble_speed: float = 0.8  # m/s out the turret front
    dribble_offset: float = 0.35  # m ahead of the turret point the ball rejoins play
    # Per-ball recapture cooldown after a dribble-eject (washing-machine fix, cold-start
    # review). An out-of-zone auto-fire dribbles the ball out the turret; without this, the
    # SAME robot's still-running intake immediately re-captures it (the dribble lands in / rolls
    # through the capture volume), producing an endless capture->dribble->capture loop (~0.7 s
    # cycle) that pins the ball in front of the mouth. For this many seconds after robot i
    # dribbles ball b, robot i cannot recapture b — the ball drifts clear of the mouth before
    # it is eligible again. Deterministic (a tick countdown, no RNG); OTHER robots may still
    # intake the ball immediately (it is loose fuel to them). 0 disables the cooldown.
    recapture_cooldown_s: float = 1.5  # s the dribbling robot cannot re-intake its own dribble

    # Intake-impact detection (deliverable 7 — a future-RL signal, no damage modeling). When
    # a robot's intake is deployed (wrist down), a contact from ANOTHER robot impinging on
    # the intake region (the front face, ahead of the bumper) with normal impulse above the
    # threshold emits an INTAKE_IMPACT event + bumps the victim's cumulative counter.
    impact_min_force: float = 200.0  # N; contact normal force above this counts as an impact
    # How far ahead of the robot's forward bumper face (local +x) the "intake region" reaches;
    # a robot-on-robot contact whose point is within this band in front of the victim (and
    # roughly within the bumper width) is an intake-region hit. 0 disables the front-band gate
    # (any robot-on-robot contact on a deployed-intake robot counts).
    impact_front_band: float = 0.25  # m ahead of the bumper face


class ShootingConfig(BaseModel):
    """Abstracted shooting validity + flight model (DESIGN §3.6).

    A shot fires on `Controls.shoot` with a non-empty hopper, subject to a fire-rate
    limit. Validity has three gates: (a) G407 -- the robot's bumper box must be at least
    partially inside its own ALLIANCE ZONE rectangle; (b) LOS -- a MuJoCo ray from the
    turret point toward the own HUB opening center is not blocked by another robot's body
    (field elements do not block: the hub net/geometry is why alliance-zone shots arc in,
    so we cast with static geoms disabled -- a documented sim simplification, and LOS is
    itself disableable since the real robot code has no LOS check, robot_code.md §9);
    (c) a range/pose envelope (max turret->hub distance). Flight time to the hub is the
    empirical `flight_a * d + flight_b` seconds. Invalid attempts follow `policy`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    policy: ShotPolicy = ShotPolicy.REFUSE
    # Manual-fire gate (mechanism rebuild). The REAL robot has no shoot button and no
    # hopper: a ball intaked flows through the "intestine" and AUTO-FIRES out the turret
    # (mechanism.transit_time later). `manual_fire=false` (default, mirrors Adam's
    # "it intakes then immediately shoots") ignores `Controls.shoot` entirely and fires on
    # transit completion. `manual_fire=true` restores button-gated firing: a ball that
    # finishes transit HOLDS at the path end until `Controls.shoot` is asserted (for a
    # future policy that wants explicit trigger control). `Controls.shoot` is retained for
    # schema stability regardless.
    manual_fire: bool = False
    los_check: bool = True  # disableable: real robot code has no LOS gate (robot_code.md §9)
    max_range: float = 8.0  # m, max turret->hub-opening distance (no minimum)
    min_range: float = 0.0  # m, tunable min (default: none)
    fire_rate: float = 4.0  # balls/s per robot (fire-rate limiter)
    # Turret muzzle offset in the robot frame (x forward, z up from body center). The LOS
    # ray originates here at ~body-center height so it lies WITHIN the robot collision
    # boxes: LOS is cast horizontally in plan view toward the hub (at the turret's own z),
    # so another robot physically between the shooter and the hub blocks the shot. (The
    # ball's real trajectory arcs up over the field to the 1.83 m opening -- that's the hub
    # net abstraction -- but the *legality* raycast is a plan-view robot-occlusion test.)
    turret_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Empirical flight-time model t = flight_a * d + flight_b (DESIGN §3.6).
    flight_a: float = 0.295  # s/m
    flight_b: float = 0.433  # s
    hub_opening_z: float = 1.83  # m, front edge of HUB opening off carpet (manual p23)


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

    # --- shot accuracy -----------------------------------------------------------------
    # Nominal hit probability with zero aim error, zero speed error, a still chassis and a
    # range inside the calibrated band. 1.0 by choice, not by measurement: no log in this
    # project records per-shot outcome, so there is nothing to fit, and leaving the nominal
    # case certain means every miss the sim produces is attributable to a named term below
    # rather than to unexplained noise.
    p_hit_nominal: float = 1.0
    sigma_aim: float = 0.0698  # rad (4 deg), GUESS -- scaled to sit just inside the aim gate
    sigma_rpm: float = 60.0  # RPM, GUESS -- anchored on the IsSpunUp band
    # GUESS. The ball leaves carrying the chassis' tangential velocity and the aim keeps
    # moving while it is in the wheels; nothing measures how much that costs.
    sigma_yaw_rate: float = 2.5  # rad/s
    range_calibrated: float = 4.436  # m, top of the band the shot model was regressed over
    sigma_range: float = 1.5  # m beyond that band, GUESS -- the model is extrapolated there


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


class MatchConfig(BaseModel):
    """Match FSM + gating settings (DESIGN §3.7, §4)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_tier: EventTierName = EventTierName.REGIONAL_DISTRICT
    # PRE_MATCH gating (DESIGN §4 / task deliverable 2). `practice_mode` = the match does
    # not run until the user starts it (M key / --auto-start); free driving is allowed in
    # PRE_MATCH. When False, the match starts automatically at reset (tick 0 = AUTO).
    practice_mode: bool = True
    # AUTO-period human lockout (DESIGN §4). The REAL field's only requirement is that no
    # HUMAN input drives a robot during AUTO — in this sandbox the human IS the point, so
    # the default is False: a human-teleop robot may be driven through AUTO (its input
    # simply replaces its auton; robots with scripted/idle teleop still run their auton).
    # True = FMS-parity behavior: every robot runs its `auton` routine through AUTO and
    # human input is locked out until TELEOP (the banner shows the countdown).
    strict_auto_lockout: bool = False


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
    # Camera feeds (build step 5 deliverable 4-5).
    feeds_on: bool = True  # feed side-panel visible by default (toggle with C)
    feed_fps: int = 24  # offscreen feed render rate, independent of top-down fps
    feed_panel_width: int = 320  # px width of each stacked feed in the side panel


class Config(BaseModel):
    """The single resolved config root (DESIGN §7)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 0
    solver: SolverConfig = Field(default_factory=SolverConfig)
    field_file: Path = _DEFAULT_FIELD
    robot_params: RobotParams = Field(default_factory=RobotParams)
    fuel: FuelConfig = Field(default_factory=FuelConfig)
    intake: IntakeConfig = Field(default_factory=IntakeConfig)
    mechanism: MechanismConfig = Field(default_factory=MechanismConfig)
    shooting: ShootingConfig = Field(default_factory=ShootingConfig)
    shooter: ShooterConfig = Field(default_factory=ShooterConfig)
    recirculation: RecirculationConfig = Field(default_factory=RecirculationConfig)
    chute: ChuteConfig = Field(default_factory=ChuteConfig)
    match: MatchConfig = Field(default_factory=MatchConfig)
    robots: tuple[RobotEntry, ...] = (
        RobotEntry(name="robot0", alliance=Alliance.BLUE, control=ControlSource.HUMAN),
    )
    render: RenderConfig = Field(default_factory=RenderConfig)
    controls: ControlsConfig = Field(default_factory=ControlsConfig)

    @property
    def num_robots(self) -> int:
        return len(self.robots)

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
