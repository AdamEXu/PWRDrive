"""The Sim API — the contract everything future hangs on (DESIGN §3.2).

    sim = Sim(config)                       # compiles MJCF once; fixed body pool
    sim.reset(seed: int) -> State           # deterministic staging
    sim.step(controls: Controls) -> State   # advances EXACTLY one 50 Hz control tick
    sim.state() -> State                    # current state, no advance

Controls / State are versioned, numpy-backed dataclasses. One control tick = exactly
5 physics substeps (DESIGN §3.1); controls held constant across the substeps. No
free-form dt in the API — the tick is fixed by config.

Schema history:
    CONTROL_SCHEMA_V1 / STATE_SCHEMA_V1 — build step 1 (chassis + reserved flags).
    CONTROL_SCHEMA_V2 — adds `extake` per-robot flag (build step 2, fuel system).
    STATE_SCHEMA_V2   — adds the fuel block (pos float32, vel float32, state enum,
                        owner) and per-robot hopper counts (build step 2). Fixed
                        width for a given config: parked balls carry their parking
                        pose, so this is directly the recording row (DESIGN §6).
    STATE_SCHEMA_V3   — adds the fixed-width MATCH block (build step 3): period, shift,
                        clock, per-alliance hub status + deactivation stamps, per-alliance
                        scores incl. fuel/tower/foul breakdown, RP progress, and the
                        synthesized game-data value once latched. Robot/fuel blocks are
                        unchanged. Fixed shapes for a given config (2 alliances), so this
                        is directly the recording row (DESIGN §3.2 / §6).
    STATE_SCHEMA_V4   — mechanism rebuild: adds the per-robot ``robot_intake_impacts`` (N,)
                        int32 cumulative count of INTAKE_IMPACT hits (another robot slamming
                        a deployed intake). Fixed width; robot/fuel/match blocks otherwise
                        unchanged. ``robot_hopper`` is unchanged in shape/dtype but now means
                        "balls in the flow-through path" (there is no hopper — the enum value
                        HOPPERED is retained for wire stability; see fuel.py / intake.py).
    CONTROL_SCHEMA_V3 — adds `wrist_cmd` (N,) int8: -1 AUTO (the legacy derived pose),
                        0 BOTTOM / 1 MIDDLE / 2 TOP. AUTO is the default, so a V2 caller
                        that never touches it gets the pre-existing trajectory exactly.
    STATE_SCHEMA_V5   — articulated intake: adds `robot_intake_damage` (N,) float32
                        cumulative [0,1]-per-collision damage severity and
                        `robot_intake_destroyed` (N,) bool. Robot/fuel/match blocks are
                        otherwise unchanged.
    STATE_SCHEMA_V6   — shooter: adds the per-robot mechanism state a shot is taken from —
                        ``robot_flywheel_rpm`` (N,2) leader/follower, ``robot_flywheel_sp``
                        (N,) commanded RPM, ``robot_spun_up`` (N,) bool, ``robot_turret``
                        (N,) robot-frame azimuth rad, ``robot_turret_err`` (N,) signed
                        shortest-path aim error rad. Fixed width; nothing else changes.
    STATE_SCHEMA_V7   — flow-through path visibility: adds `robot_path_jammed` (N,) uint8
                        (PRIVILEGED — unmeasurable on hardware, like `robot_hopper`),
                        `robot_shot_exit` (N,) bool and `robot_feed_dry` (N,) int32 (both
                        reconstructible on hardware; see intake.py "What a policy is allowed
                        to see"). The FUEL block is unchanged in shape but changes meaning:
                        a HOPPERED ball now reports its real position INSIDE the robot at
                        its place in the intestine queue, not an off-field parking slot.
                        IN_FLIGHT and CHUTE_QUEUED balls still park.

RNG stream split (DESIGN §3.1 determinism contract). The Sim seeds ONE root
``numpy.Generator`` from the seed, then derives independent child streams via
``root.spawn`` at reset. Spawning does not perturb the root's own draw sequence, so the
fuel-staging + intake logic (which draws from the root, exactly as in step 2) stays
bit-identical to the pre-step-3 behavior. Documented spawn order (index -> consumer):

    root                    -> fuel.reset staging jitter + intake capture/extake rolls
    child[0] = "match"      -> MatchFSM game-data tiebreak coin flip
    child[1] = "shooting"   -> ShootingSystem recirculation exit pick + exit-velocity jitter
    child[2] = "chute"      -> scripted human-player chute-release velocity jitter
    child[3] = "domain"     -> domain randomization; itself spawns three grandchildren
                               (episode parameter draw, per-tick loop overruns, sensor
                               noise). It came last on purpose: SeedSequence derives child i
                               from spawn_key + (i,), so appending it leaves children 0-2
                               bit-identical to a build without it, and a config with
                               dr.enabled = False reproduces the pre-DR trajectory exactly.
    child[4] = "scatter"    -> ShootingSystem scatter of the shots, where a robot has any;
                               appended for the same reason. With `handicaps.scatter` a
                               stream of its own seed instead

Purity (DESIGN §3.0): imports only mujoco / numpy / config / core. No renderer, no GL.
"""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass, field

import mujoco
import numpy as np

from pwrdrive.config.models import Alliance as ConfigAlliance
from pwrdrive.config.models import Config, ConfigError, EventTierName, MatchRules
from pwrdrive.config.models import ControlSource as ControlSourceKind
from pwrdrive.core import carpet, fouls
from pwrdrive.core.drivetrain import SwerveDrivetrain
from pwrdrive.core.field_plan import trench_legs
from pwrdrive.core.fuel import FuelSystem
from pwrdrive.core.intake import IntakeSystem, PathState
from pwrdrive.core.match import (
    FULL_MATCH_DURATION,
    TICK_DT,
    EventType,
    HubStatus,
    MatchEvent,
    MatchFSM,
    MatchState,
)
from pwrdrive.core.model import (
    INTAKE_HALF_LEN,
    INTAKE_RADIUS,
    build_model,
    intake_collider_pose,
    load_field,
    our_intake_geoms,
)
from pwrdrive.core.observe import Observation, ObservationModel
from pwrdrive.core.randomize import DomainSample
from pwrdrive.core.randomize import nominal as nominal_domain
from pwrdrive.core.randomize import sample as sample_domain
from pwrdrive.core.scoring import Alliance, EventTier, FoulLevel, Period
from pwrdrive.core.shooting import ShootingSystem, ShotResult
from pwrdrive.core.substeps import Substeps, hooked, why_not
from pwrdrive.dynamics import (
    FlywheelState,
    PowerParams,
    WristState,
    accessory_current,
    from_mechanism_config,
    step_flywheel,
)

_MJ_STEP = mujoco.mj_step

# M5 spawn-validation penetration tolerance: a start pose whose bumper AABB sinks more than
# this (metres) into a wall / trench leg or another robot's spawn box is a config typo. An
# edge-graze / light touch under this stays legal (robots may legitimately spawn hugging an
# obstacle or lined up close for defense) — the check catches the typo class, not every kiss.
_SPAWN_PENETRATION_TOL = 0.15

CONTROL_SCHEMA_V1 = "CONTROL_SCHEMA_V1"  # historical (step 1)
STATE_SCHEMA_V1 = "STATE_SCHEMA_V1"  # historical (step 1)
CONTROL_SCHEMA_V2 = "CONTROL_SCHEMA_V2"
STATE_SCHEMA_V2 = "STATE_SCHEMA_V2"  # historical (step 2)
STATE_SCHEMA_V3 = "STATE_SCHEMA_V3"  # historical (step 3)
STATE_SCHEMA_V4 = "STATE_SCHEMA_V4"  # historical (mechanism rebuild)
CONTROL_SCHEMA_V3 = "CONTROL_SCHEMA_V3"  # + wrist_cmd
STATE_SCHEMA_V5 = "STATE_SCHEMA_V5"  # historical (+ robot_intake_damage / _destroyed)
STATE_SCHEMA_V6 = "STATE_SCHEMA_V6"  # historical (shooter: flywheel/turret state)
STATE_SCHEMA_V7 = "STATE_SCHEMA_V7"  # + robot_path_jammed / robot_shot_exit / robot_feed_dry

# `Controls.wrist_cmd` values. AUTO keeps the derived pose (BOTTOM while intaking or
# holding fuel, MIDDLE otherwise); the three explicit values are the only setpoints the
# real robot code commands (IntakeConstants.WristRaiseLocation).
WRIST_CMD_AUTO = -1
WRIST_CMD_BOTTOM = 0
WRIST_CMD_MIDDLE = 1
WRIST_CMD_TOP = 2

# Contact-normal |z| above which static field geometry bearing on a deployed intake is
# JACKING it rather than hitting it (`_jack_severity`). A 15 deg BUMP ramp reads 0.966 and a
# wall reads ~0; the same 45 deg split `drivetrain._MIN_GROUND_NZ` uses for ground vs wall.
_JACK_NZ = 0.5
_NO_CONTACTS = np.zeros(0, np.int64)

# Config event-tier name -> core EventTier.
_EVENT_TIER_MAP = {
    EventTierName.REGIONAL_DISTRICT: EventTier.REGIONAL_DISTRICT,
    EventTierName.DISTRICT_CHAMP: EventTier.DISTRICT_CHAMP,
    EventTierName.CHAMPIONSHIP: EventTier.CHAMPIONSHIP,
}
_CONFIG_ALLIANCE_MAP = {ConfigAlliance.BLUE: Alliance.BLUE, ConfigAlliance.RED: Alliance.RED}
# Fixed alliance order for the State match block (index 0 = RED, 1 = BLUE).
_ALLIANCE_ORDER = (Alliance.RED, Alliance.BLUE)

# Enum -> compact integer codes for the fixed-width State match block.
_MATCH_STATE_CODE = {
    MatchState.PRE_MATCH: 0,
    MatchState.AUTO: 1,
    MatchState.TELEOP: 2,
    MatchState.POST_MATCH: 3,
}
_PERIOD_CODE = {
    Period.AUTO: 0,
    Period.TRANSITION: 1,
    Period.SHIFT1: 2,
    Period.SHIFT2: 3,
    Period.SHIFT3: 4,
    Period.SHIFT4: 5,
    Period.ENDGAME: 6,
}
_PERIOD_SHIFT = {Period.SHIFT1: 1, Period.SHIFT2: 2, Period.SHIFT3: 3, Period.SHIFT4: 4}
_HUB_STATUS_CODE = {
    HubStatus.HUB_NONE: 0,
    HubStatus.HUB_BOTH: 1,
    HubStatus.HUB_ACTIVE: 2,
    HubStatus.HUB_WARNING: 3,
    HubStatus.HUB_INACTIVE: 4,
}


@dataclass(frozen=True)
class _IntakeEvent:
    """A synthesized intake event (CAPTURE / EXTAKE) for the recording stream (DESIGN §6).

    Structurally matches ``core.shooting.ShotEvent`` (tick, robot, kind, data) so the
    recorder flattens it identically. Produced read-only from the fuel-state diff — it
    carries no physics meaning beyond marking the transition instant."""

    tick: int
    robot: int
    kind: str
    data: tuple = ()


@dataclass(slots=True)
class _ImpactEpisode:
    """One run of consecutive ticks in which the same geom pair is in contact on a robot's
    intake collider (docs/intake_damage_and_trench.md §3.2).

    Severity is a function of the closing speed at ONSET — solver-independent, unlike the
    peak constraint force the old force gate used — scaled by the normal impulse the
    episode has accumulated, which is what separates a glancing tap from a full-body slam.

    A JACKED episode is the exception and runs on impulse alone: see `Sim._jack_severity`.
    """

    v_n: float  # closing speed along the contact normal on the episode's first tick, m/s
    j: float  # accumulated normal impulse, N.s
    credited: float  # severity already added to robot_intake_damage
    began: int
    tick: int  # last tick this pair was seen in contact
    jacked: bool = False  # field geometry bearing UP on the arm — graded on impulse instead


@dataclass
class Controls:
    """Per-tick control input (DESIGN §3.2, CONTROL_SCHEMA_V2).

    Per-robot chassis command (field-relative m/s, rad/s) + mechanism flags. The tick is
    fixed by config — no dt here.
    """

    schema: str = CONTROL_SCHEMA_V3
    # (N, 3) field-relative chassis command (vx, vy, omega).
    chassis: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    # (N,) intake deployed+running (captures fuel in the mouth — DESIGN §3.6).
    intake_active: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=bool))
    # (N,) reversed intake: ejects hoppered fuel out the mouth. Takes precedence over
    # intake_active when both are set.
    extake: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=bool))
    # (N,) abstracted shot request — wired in build step 3, carried for schema
    # stability.
    shoot: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=bool))
    # (N,) commanded wrist setpoint: WRIST_CMD_AUTO / _BOTTOM / _MIDDLE / _TOP. The wrist
    # is a real second-order state, so this is a setpoint, not a pose — MIDDLE -> TOP is
    # 2.1 s of committed travel and the trench constraint lives entirely in that travel.
    wrist_cmd: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int8))
    # (N, 2) field point the turret aims at. None or NaN: the own hub, and a ready ball leaves
    # by itself. A robot with a point here fires only while its `shoot` is set. Left without a
    # type so that it is not a field: those are CONTROL_SCHEMA_V3, which the golden sessions pin.
    aim = None
    # (N,) bool or None, untyped for the same reason. A robot without storage shoots what is inside
    # it whatever its `shoot` says; where this is set its balls wait at the muzzle for `shoot`.
    hold = None
    # (N,) bool or None, untyped for the same reason. Robots whose driver pulls the trigger himself;
    # the app holds it down for the others (control/trigger.py).
    fires = None

    @classmethod
    def zeros(cls, num_robots: int) -> Controls:
        return cls(
            chassis=np.zeros((num_robots, 3)),
            intake_active=np.zeros(num_robots, dtype=bool),
            extake=np.zeros(num_robots, dtype=bool),
            shoot=np.zeros(num_robots, dtype=bool),
            wrist_cmd=np.full(num_robots, WRIST_CMD_AUTO, dtype=np.int8),
        )


@dataclass
class MatchStateBlock:
    """Fixed-width MATCH block of the State (DESIGN §3.2, STATE_SCHEMA_V3).

    Per-alliance fields are length-2 arrays in a FIXED order: index 0 = RED, 1 = BLUE
    (see ``_ALLIANCE_ORDER``). Everything here is derivable from the MatchFSM + ScoreState;
    it is snapshotted into fixed-shape numpy so the recording row width never varies.
    """

    running: bool  # match started (not PRE_MATCH) and not yet POST_MATCH.
    match_state: int  # MatchState code: 0 PRE / 1 AUTO / 2 TELEOP / 3 POST.
    period: int  # Period code (0..6) or -1 pre/post-match.
    shift: int  # 0 none, 1..4 during SHIFT1..4, else 0 (AUTO/TRANS/ENDGAME).
    clock: float  # seconds REMAINING in the match (160 - elapsed enabled time).
    elapsed: float  # elapsed enabled seconds since AUTO start.
    game_data_latched: bool
    game_data: int  # -1 none, 0 RED inactive in SHIFT1, 1 BLUE inactive in SHIFT1.
    # Per-alliance [RED, BLUE]:
    hub_status: np.ndarray  # (2,) int8 HubStatus code (0 NONE/1 BOTH/2 ACTIVE/3 WARN/4 INACTIVE)
    hub_active: np.ndarray  # (2,) bool current active flag (ignoring grace).
    hub_deactivated_at: np.ndarray  # (2,) float32 deactivation time (-1 if never).
    match_points: np.ndarray  # (2,) int32 total match points.
    auto_fuel: np.ndarray  # (2,) int32
    teleop_fuel: np.ndarray  # (2,) int32
    tower_points: np.ndarray  # (2,) int32
    foul_points: np.ndarray  # (2,) int32
    rp_total: np.ndarray  # (2,) int32 ranking points
    rp_flags: np.ndarray  # (2, 5) bool: energized, supercharged, traversal, win, tie

    def copy(self) -> MatchStateBlock:
        return MatchStateBlock(
            running=self.running,
            match_state=self.match_state,
            period=self.period,
            shift=self.shift,
            clock=self.clock,
            elapsed=self.elapsed,
            game_data_latched=self.game_data_latched,
            game_data=self.game_data,
            hub_status=self.hub_status.copy(),
            hub_active=self.hub_active.copy(),
            hub_deactivated_at=self.hub_deactivated_at.copy(),
            match_points=self.match_points.copy(),
            auto_fuel=self.auto_fuel.copy(),
            teleop_fuel=self.teleop_fuel.copy(),
            tower_points=self.tower_points.copy(),
            foul_points=self.foul_points.copy(),
            rp_total=self.rp_total.copy(),
            rp_flags=self.rp_flags.copy(),
        )


@dataclass
class State:
    """Snapshot of the sim (DESIGN §3.2, STATE_SCHEMA_V3). Numpy-backed, fixed shapes for
    a given config. This is also the recording row (§6) and the future
    observation-extraction surface.

    Fuel block: index == stable ball id for the whole session. Parked balls
    (HOPPERED / IN_FLIGHT / CHUTE_QUEUED) report their parking pose and zero velocity,
    keeping the row width fixed.
    """

    schema: str
    tick: int  # control ticks since reset
    sim_time: float  # seconds
    # match block (STATE_SCHEMA_V3):
    match: MatchStateBlock
    # robots[N]:
    robot_pose: np.ndarray  # (N, 3) x, y, yaw (2D pose in the field frame)
    robot_z: np.ndarray  # (N,) body z
    robot_quat: np.ndarray  # (N, 4) full orientation (w, x, y, z)
    robot_vel: np.ndarray  # (N, 6) world linear (3) + angular (3) velocity
    robot_last_controls: np.ndarray  # (N, 3) last field-relative chassis command applied
    robot_hopper: np.ndarray  # (N,) int16 flow-through-path ball count (no hopper; see V4 note)
    robot_intake_impacts: np.ndarray  # (N,) int32 cumulative INTAKE_IMPACT count (V4)
    robot_intake_down: np.ndarray  # (N,) bool intake deployed (wrist down) this tick (V4)
    robot_intake_damage: np.ndarray  # (N,) float32 cumulative impact severity (V5)
    robot_intake_destroyed: np.ndarray  # (N,) bool intake written off (V5)
    # shooter[N] (V6) — the mechanism state a shot is released from (core/shooter.py):
    robot_flywheel_rpm: np.ndarray  # (N, 2) leader, follower actual wheel speed
    robot_flywheel_sp: np.ndarray  # (N,) commanded RPM (distance model, or idle base speed)
    robot_spun_up: np.ndarray  # (N,) bool both wheels inside the 60 RPM band
    robot_turret: np.ndarray  # (N,) robot-frame turret azimuth, rad
    robot_turret_err: np.ndarray  # (N,) signed shortest-path aim error, rad
    # Flow-through path (V7). ``robot_hopper`` (occupancy) and ``robot_path_jammed`` are
    # PRIVILEGED: the real robot has no ball sensor, roller encoder or limit switch anywhere
    # in the path and no fault bit that ever fires on a jam, so neither is measurable on
    # hardware (docs/mechanism_parameters.md §2). Use them for reward shaping or a critic,
    # never as policy input. The two that follow ARE measurable — see intake.py.
    robot_path_jammed: np.ndarray  # (N,) uint8 jammed balls in the path (V7, PRIVILEGED)
    robot_shot_exit: np.ndarray  # (N,) bool a ball left the turret this tick (V7)
    robot_feed_dry: np.ndarray  # (N,) int32 ticks intaking with no turret exit (V7)
    # fuel[pool]:
    fuel_pos: np.ndarray  # (P, 3) float32 world position (parking pose when parked)
    fuel_vel: np.ndarray  # (P, 3) float32 linear velocity (zeros when parked)
    fuel_state: np.ndarray  # (P,) uint8 FuelState enum value
    fuel_owner: np.ndarray  # (P,) int16 owning robot id, -1 when unowned

    def copy(self) -> State:
        return State(
            schema=self.schema,
            tick=self.tick,
            sim_time=self.sim_time,
            match=self.match.copy(),
            robot_pose=self.robot_pose.copy(),
            robot_z=self.robot_z.copy(),
            robot_quat=self.robot_quat.copy(),
            robot_vel=self.robot_vel.copy(),
            robot_last_controls=self.robot_last_controls.copy(),
            robot_hopper=self.robot_hopper.copy(),
            robot_intake_impacts=self.robot_intake_impacts.copy(),
            robot_intake_down=self.robot_intake_down.copy(),
            robot_intake_damage=self.robot_intake_damage.copy(),
            robot_intake_destroyed=self.robot_intake_destroyed.copy(),
            robot_flywheel_rpm=self.robot_flywheel_rpm.copy(),
            robot_flywheel_sp=self.robot_flywheel_sp.copy(),
            robot_spun_up=self.robot_spun_up.copy(),
            robot_turret=self.robot_turret.copy(),
            robot_turret_err=self.robot_turret_err.copy(),
            robot_path_jammed=self.robot_path_jammed.copy(),
            robot_shot_exit=self.robot_shot_exit.copy(),
            robot_feed_dry=self.robot_feed_dry.copy(),
            fuel_pos=self.fuel_pos.copy(),
            fuel_vel=self.fuel_vel.copy(),
            fuel_state=self.fuel_state.copy(),
            fuel_owner=self.fuel_owner.copy(),
        )


def _quat_to_yaw(quat: np.ndarray) -> float:
    """Yaw (rotation about z) from a (w, x, y, z) quaternion."""
    w, x, y, z = quat
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(np.arctan2(siny_cosp, cosy_cosp))


class Sim:
    """Headless simulation core (DESIGN §3.2). Compiles the MJCF once; the body pool is
    fixed for the instance's lifetime. Config is immutable per instance."""

    def __init__(self, config: Config, visual=None):
        self._config = config
        self._model = build_model(config, visual=visual)
        self._data = mujoco.MjData(self._model)
        self._n = config.num_robots
        self._substeps = config.solver.substeps
        self._dt = config.solver.timestep
        self._has_visual = visual is not None

        self._drivetrain = SwerveDrivetrain(self._model, config, self._n)
        self._field = load_field(config.field_file)
        self._fuel = FuelSystem(self._model, config, self._field)
        self._intake = IntakeSystem(config, self._fuel, self._field)
        self._shooting = ShootingSystem(config, self._fuel, self._field)

        self._fast: Substeps | None = None  # from the first reset on
        self._carpet: carpet.Carpet | None = None

        # Per-robot scoring alliance + config-alliance name (for chute policy / HUD).
        self._robot_alliance: list[Alliance] = [
            _CONFIG_ALLIANCE_MAP[e.alliance] for e in config.robots
        ]
        self._robot_alliance_name: list[str] = [str(e.alliance.value) for e in config.robots]
        self._event_tier = _EVENT_TIER_MAP[config.match.event_tier]
        # Phase-gating masks (DESIGN §4, FMS parity).
        #  * _is_human: teleop source is human -> its input is ignored after match end.
        #  * _auton_is_idle: this robot opts OUT of running an auton (config auton = "idle")
        #    -> it stands still through AUTO, so its commands are zeroed during AUTO. A robot
        #    with a real auton ("scripted:<name>") runs it during AUTO; the app supplies the
        #    auton-generated commands for that robot and the sim passes them through (the
        #    CONTROLS RECORDED are the auton controls actually applied — recording-faithful).
        #    Human input during AUTO is ignored because the app feeds the auton source for
        #    every non-idle-auton robot in AUTO, never the human source.
        self._is_human = np.array(
            [e.control == ControlSourceKind.HUMAN for e in config.robots], dtype=bool
        )
        self._auton_is_idle = np.array([e.auton_is_idle for e in config.robots], dtype=bool)

        # Cached per-robot free-joint qpos/qvel addresses.
        self._qpos_adr: list[int] = []
        self._qvel_adr: list[int] = []
        self._body_ids: list[int] = []
        for i in range(self._n):
            jid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, f"robot{i}_free")
            self._qpos_adr.append(int(self._model.jnt_qposadr[jid]))
            self._qvel_adr.append(int(self._model.jnt_dofadr[jid]))
            self._body_ids.append(
                mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, f"robot{i}")
            )

        self._shooting.bind_model(self._model, self._body_ids)
        self._old = config.match.rules is MatchRules.OLD
        self._fouls = fouls.book(1, self._n, config.fuel.pool_size)
        self._foul_rules = fouls.rules(config, self._field)
        self._shooting.bind_referee(self._fouls, self._foul_rules)
        if self._foul_rules.on:
            fouls.compiled()
        self._sides = np.array([_ALLIANCE_ORDER.index(a) for a in self._robot_alliance], np.int64)
        self._geom_party = np.full(self._model.ngeom, -1)  # the robot that a geom is part of
        for g in range(self._model.ngeom):
            name = self._model.geom(g).name
            if name.startswith("robot") and name.endswith(("_box", "_intake")):
                self._geom_party[g] = int(name[5 : name.index("_")])
        # Bind the intake's path-cleanup callback so a launched front ball is dropped from
        # the flow-through bookkeeping.
        self._shooting.bind_intake(self._intake.on_fired)

        # Per-robot COLLISION-BOX geom ids (robot<i>_box) for intake-impact detection.
        self._robot_box_geom = np.array(
            [
                mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, f"robot{i}_box")
                for i in range(self._n)
            ],
            dtype=np.int32,
        )
        # Per-robot cumulative intake-impact counter (schema V4). A defensive contact from
        # another robot on a deployed intake bumps the victim's counter (deliverable 7).
        self._intake_impacts = np.zeros(self._n, dtype=np.int32)
        # Cached geom-id lookups for the impact detector's hot-path pre-filter.
        self._box_to_robot: dict[int, int] = {
            int(g): i for i, g in enumerate(self._robot_box_geom) if g >= 0
        }
        self._robot_box_set = self._robot_box_geom[self._robot_box_geom >= 0]

        # Articulated intake collider (docs/intake_damage_and_trench.md §2). One massless
        # OBB per robot on the robot's own body; its geom_pos/geom_quat are rewritten from
        # the wrist state before every substep block.
        self._intake_geom = np.array(
            [
                mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, f"robot{i}_intake")
                for i in range(self._n)
            ],
            dtype=np.int32,
        )
        self._intake_to_robot: dict[int, int] = {
            int(g): i for i, g in enumerate(self._intake_geom) if g >= 0
        }
        self._intake_geom_set = self._intake_geom[self._intake_geom >= 0]
        names = ("intake_roller", "intake_plate0", "intake_plate1")
        found = {i: [mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, f"robot{i}_{n}")
                     for n in names] for i in range(self._n)}  # fmt: skip
        self._our_intake_geoms = {i: gids for i, gids in found.items() if min(gids) >= 0}
        self._box_hz = config.robot_params.robot_height / 2.0
        # Cumulative damage severity in [0, 1] per collision, and the write-off latch
        # (schema V5), which stops the intake until the next reset.
        self._intake_damage = np.zeros(self._n, dtype=np.float64)
        self._intake_destroyed = np.zeros(self._n, dtype=bool)
        # Open contact episodes, keyed (victim robot, other geom id) -> _ImpactEpisode.
        self._impact_episodes: dict[tuple[int, int], _ImpactEpisode] = {}
        self._watched_arms = np.zeros(self._model.ngeom, dtype=bool)
        self._watched_arms[self._intake_geom_set] = not self._old
        # The tick's contacts of the arms: two geoms, normal, point and impulse.
        self._hits, self._hits_n = np.zeros((4 * self._n + 16, 9)), np.zeros(1, np.int64)
        # Planar velocity at the START of the current tick — the closing speed at contact
        # onset, before the substeps that resolve the impact have bled it off.
        self._pre_planar_vel = np.zeros((self._n, 2))
        self._pre_vel3 = np.zeros((self._n, 3))
        self._pre_omega3 = np.zeros((self._n, 3))
        self._pre_xpos = np.zeros((self._n, 3))
        # Pre-tick robot free-joint pose, restored on a trench strike (_check_trench_strike).
        self._pre_free_qpos = np.zeros((self._n, 7))
        # Trench ceiling slab footprints (name, x_min, y_min, x_max, y_max), read back off
        # the compiled colliders rather than re-derived from the field TOML so the analytic
        # trench test can never drift from the geometry the solver sees.
        self._ceiling_slabs: list[tuple[str, float, float, float, float]] = []
        for gid in range(self._model.ngeom):
            name = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_GEOM, gid)
            if not name or not name.endswith("_ceiling"):
                continue
            px, py = self._model.geom_pos[gid][:2]
            hx, hy = self._model.geom_size[gid][:2]
            self._ceiling_slabs.append((name, px - hx, py - hy, px + hx, py + hy))
        # Per-tick disabled-robot mask (set by _gate_controls); a disabled robot's
        # flow-through mechanism halts (no transit advance, no auto-fire).
        self._gate_mask = np.zeros(self._n, dtype=bool)

        # Visual rig joints (build step 5, DESIGN §3.4): position-driven each tick from
        # core mechanism state (turret takes the simulated slew angle; wrist mirrors
        # intake). qpos addresses cached per robot; -1 when the model has no visual meshes
        # (primitive path). This is a KINEMATIC display update — no dynamics — written in
        # core (display-free): the joint TARGET is derived from core state, the qpos write
        # is a plain array assignment; nothing here touches a renderer.
        self._turret_qadr: list[int] = []
        self._wrist_qadr: list[int] = []
        for i in range(self._n):
            self._turret_qadr.append(self._joint_qadr(f"robot{i}_turret_joint"))
            self._wrist_qadr.append(self._joint_qadr(f"robot{i}_index_wrist_joint"))

        # Home qpos (staging) captured from the compiled model.
        self._home_qpos = self._model.qpos0.copy()

        # Pre-settle duration in physics steps (deterministic part of reset()).
        self._settle_steps = int(round(config.fuel.settle_time / self._dt))

        self._tick = 0
        self._last_events: list = []  # this tick's recording events (DESIGN §6).
        self._rng: np.random.Generator = np.random.default_rng(config.seed)
        self._last_controls = np.zeros((self._n, 3))
        # Last applied intake-deploy COMMAND per robot. What the wrist actually did with
        # that command is `self._wrist`, below.
        self._last_intake_active = np.zeros(self._n, dtype=bool)
        # Intake wrist: a real, commanded, second-order state on the shared model, not a
        # boolean mirrored into a display joint. It rests ON its hard stop at u_bottom
        # whenever it is unpowered, which is where a match starts.
        self._wrist_p = from_mechanism_config(config.mechanism)
        self._wrist = WristState.at((self._n,), self._wrist_p.u_bottom)
        self._wrist_down = self._wrist.deployed(self._wrist_p)

        # Pack load above the drivetrain. The shooter is abstracted (there is no flywheel
        # anywhere in core/shooting.py and this does not add one to the shot path) but it is
        # the biggest single mechanism draw on the robot, so its SPEED is carried here for
        # the sole purpose of spending amps: spin-up at the current limit, a measured 12.7%
        # dip per ball out the turret, and a current-limited recovery from each dip.
        self._power_p = PowerParams()
        self._flywheel = FlywheelState.idle((self._n,), self._power_p)
        self._accessory_a = np.zeros(self._n)
        self._shots_this_tick = np.zeros(self._n)

        # Match lifecycle (DESIGN §3.7, §4). `_match_running` gates whether FSM ticks
        # advance. In practice_mode the match is idle until start_match(); otherwise it
        # starts at reset. `_match_start_tick` records the Sim tick at which AUTO began so
        # the FSM's tick (enabled time) is offset from the Sim's free-running tick.
        self._fsm: MatchFSM | None = None
        self._match_running = False
        self._match_start_tick = 0
        # RNG child streams (spawned at reset — see the module RNG-split doc).
        self._rng_match: np.random.Generator | None = None
        self._rng_shooting: np.random.Generator | None = None
        self._rng_chute: np.random.Generator | None = None
        self._rng_domain: np.random.Generator | None = None
        # Domain randomization + the sensor model (DESIGN §3.5). Both are resampled at
        # every reset; the nominal draw reproduces the checked-in config exactly.
        self._domain: DomainSample = nominal_domain(
            config.robot_params, config.observation, self._n
        )
        self._observe = ObservationModel(self._n, TICK_DT)
        # Compiled mass properties, so a randomized episode is a write over the NOMINAL
        # values rather than over the previous episode's draw.
        self._nominal_mass = self._model.body_mass.copy()
        self._nominal_inertia = self._model.body_inertia.copy()
        self._const_stale = False
        # Chute-release cooldown per outpost (0 = blue end, 1 = red end).
        self._chute_cd = np.zeros(2, dtype=np.int32)

        # G403 auto-foul (DESIGN §3.7, manual G403): during AUTO, a robot whose bumper box is
        # FULLY past the center line onto the opponent's side gives a MAJOR foul (15) to the
        # opponent, once per robot per AUTO. Center line = field mid-x. Per-robot bumper
        # half-extents (rotated-box world AABB uses these). `_g403_fouled[i]` latches once a
        # robot has been penalized this AUTO so escalation-per-contact stays out of scope
        # (documented). Re-armed at each reset.
        self._center_x = float(self._field.center[0])
        rp = config.robot_params
        self._bumper_hx = rp.bumper_length / 2.0
        self._bumper_hy = rp.bumper_width / 2.0
        self._g403_fouled = np.zeros(self._n, dtype=bool)

        # Solid-obstacle AABBs for spawn validation (M5): [(name, x_min, y_min, x_max,
        # y_max), ...]. Full-height blockers a carpet robot cannot be inside — walls, hubs,
        # towers, outposts, depot trays, and trench LEG columns. Drive-over BUMPs and the
        # drive-under trench CEILING are intentionally excluded (a robot legitimately sits
        # on/under them). Cheap AABB test — catches the config typo class, not a perfect
        # collision query.
        self._spawn_obstacles = self._build_spawn_obstacles()

        # Enforce single-threaded MuJoCo (DESIGN §3.1) — no per-step thread pool.
        # (mj_step is single-threaded by default; we never create a threadpool.)

    # --- API (DESIGN §3.2) -----------------------------------------------------------

    @property
    def config(self) -> Config:
        return self._config

    @property
    def model(self) -> mujoco.MjModel:
        return self._model

    @property
    def fuel(self) -> FuelSystem:
        """The fuel pool state machine (read/transition access for match logic)."""
        return self._fuel

    @property
    def shooting(self) -> ShootingSystem:
        """The abstracted-shooting system (read access for HUD / tests)."""
        return self._shooting

    @property
    def intake(self) -> IntakeSystem:
        """The intake + flow-through mechanism (read access for the HUD's intake/intestine
        indicator: ``intake.path_occupancy(i)`` gives the live front-to-back jam state)."""
        return self._intake

    def module_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-module (azimuth, commanded speed, commanded azimuth), each (N, 4), body
        frame. Debug/validation only — deliberately NOT in ``State``: exposing azimuth to a
        policy also obliges modelling the encoder's 1/4096-rotation quantization, which is
        a separate decision from simulating the dynamics."""
        return self._drivetrain.module_state()

    def observation(self) -> Observation:
        """What each robot's own estimator believes this tick — the surface a POLICY reads.

        Ground truth stays in ``State``; this is the same instant seen through a gyro whose
        bias drifts, odometry that scrubs, and a transport delay. Identity (a copy of truth)
        unless ``ObservationConfig`` or ``DomainRandomization`` turns the sensor model on.
        Advanced once per ``step``, so reading it twice cannot change it."""
        return self._observe.observation()

    @property
    def domain(self) -> DomainSample:
        """This episode's sampled plant + sensor parameters (nominal when DR is off).

        Recordings do NOT yet carry this, so a session recorded with ``dr.enabled`` is not
        re-simulable from its header alone — read it here and store it alongside."""
        return self._domain

    def module_drive_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-module (rolling speed, stator current, bus voltage) from the last substep —
        (N, 4), (N, 4), (N,). Debug/validation only; it is what lets an acceptance gate say
        which of the two current limits or the pack was binding."""
        return self._drivetrain.module_drive_state()

    @property
    def robot_alliance_names(self) -> list[str]:
        """Per-robot config-alliance name ("blue"/"red"), for HUD grouping."""
        return list(self._robot_alliance_name)

    def reset(self, seed: int) -> State:
        """Deterministic staging. Resets data to home qpos, reseeds the single model
        RNG (DESIGN §3.1), stages the fuel pool (manual layout + seeded jitter), then
        pre-settles the scene with a fixed number of physics steps so t=0 starts from
        rest (no staging pop). The settle run is plain mj_step — fully deterministic —
        and the clock is rewound to 0 afterwards.

        Domain randomization (DESIGN §3.5) is drawn here, before any physics: mass and MOI
        are model constants, so they are written into the compiled model and the derived
        constants recomputed BEFORE the data is reset and the fuel pre-settle runs."""
        self._rng = np.random.default_rng(seed)
        # Spawn independent child streams BEFORE any root draw (see the module RNG-split
        # doc). Spawning does not perturb the root's own draw sequence, so fuel/intake
        # stay bit-identical to step 2. Order is fixed: match, shooting, chute, domain.
        self._rng_match, self._rng_shooting, self._rng_chute, self._rng_domain = self._rng.spawn(4)
        self._draw_domain()

        mujoco.mj_resetData(self._model, self._data)
        self._data.qpos[:] = self._home_qpos
        self._data.qvel[:] = 0.0
        self._data.xfrc_applied[:] = 0.0

        # M5: validate configured start poses against field collision geometry + each other
        # BEFORE the physics settle, so a typo'd start_pose fails fast with a clear message
        # instead of exploding in the settle solver.
        self._validate_start_poses()

        self._tick = 0
        self._last_controls[:] = 0.0
        self._last_intake_active[:] = False
        self._wrist = WristState.at((self._n,), self._wrist_p.u_bottom)
        self._wrist_down = self._wrist.deployed(self._wrist_p)
        self._flywheel.reset_where(np.ones(self._n, bool), self._power_p)
        if self._starts_disabled:
            self._flywheel.rpm[:] = 0.0
        self._accessory_a[:] = 0.0
        self._shots_this_tick[:] = 0.0
        self._drivetrain.reset()
        self._intake.reset()
        self._shooting.reset()
        self._shooting.scatter_rng = self._rng.spawn(1)[0]
        self._handicap(seed)
        self._chute_cd[:] = 0
        self._g403_fouled[:] = False
        fouls.clear(self._fouls, slice(None))

        # Match FSM (fresh per reset; consumes the "match" child stream for its tiebreak).
        self._fsm = MatchFSM(self._rng_match, event_tier=self._event_tier, old_rules=self._old)
        self._match_running = not self._config.match.practice_mode
        self._match_start_tick = 0

        # Robot start positions (from home qpos) let staging avoid compiling balls
        # into a robot that starts inside the neutral-zone staging box.
        robot_xy = np.array([self._data.qpos[qa : qa + 2] for qa in self._qpos_adr]).reshape(
            self._n, 2
        )
        self._fuel.reset(self._data, self._rng, robot_xy)

        # Register the preloaded path balls with the intake. They start STAGED (held at rest,
        # no transit) so they do NOT self-fire during PRE_MATCH (B1 fix). They begin transit
        # at match start (start_match -> release_staged), or immediately here when the match is
        # already running (practice_mode=False: the match starts at reset, so the AUTO volley
        # begins at tick 0).
        for robot in range(self._n):
            self._intake.seed_preload(robot, list(self._fuel.hoppers[robot]), 0)
        if self._match_running:
            self._intake.release_staged(0)

        # Reset the per-robot cumulative intake-impact counter (schema V4) and the
        # articulated intake's damage state (V5); park the collider at the rest pose.
        self._intake_impacts[:] = 0
        self._intake_damage[:] = 0.0
        self._intake_destroyed[:] = False
        self._impact_episodes.clear()
        self._pre_planar_vel[:] = 0.0
        self._pre_vel3[:] = 0.0
        self._pre_omega3[:] = 0.0
        self._update_intake_collider()

        for _ in range(self._settle_steps):
            mujoco.mj_step(self._model, self._data)
        self._data.time = 0.0
        self._intake.place_carried(self._data, self._robot_pose4(), self._robot_planar_vel())

        mujoco.mj_forward(self._model, self._data)
        # Flywheel + turret start from the SETTLED pose, not the pre-settle one.
        if self._starts_disabled:
            self._shooting.shooter.spin_down()
        else:
            self._shooting.arm(self._robot_pose4(), self._fuel.hopper_counts())
        self._update_visual_joints()
        if self._carpet is None and not carpet.why_not(self._model, self._fuel, self._body_ids):
            self._carpet = carpet.Carpet(
                self._model, self._data, self._fuel, self._body_ids, self._qpos_adr
            )
        if self._fast is None and not why_not(self._drivetrain) and Substeps.readable(self._data):
            ours = self._intake.ours.values()
            struck = self._watched_arms, self._hits, self._hits_n
            self._fast = Substeps(
                self._model, self._data, self._drivetrain, ours, struck, self._carpet
            )
            self._fast.run(self._last_controls, self._dt, 0)  # compiles
        st = self.state()
        # The estimator starts on truth: odometry is zeroed at the start of a match, so its
        # error is zero at t=0 by construction and everything after that is accumulation.
        self._observe.reset(st.robot_pose, st.robot_vel[:, [0, 1, 5]])
        return st

    def _handicap(self, seed: int) -> None:
        h = self._config.handicaps
        if h.scatter:
            self._shooting.scatter[:] = h.scatter
            # The stream of `strategist.mujoco_match`, so that a match here can equal one there.
            self._shooting.scatter_rng = np.random.default_rng((seed, 7))
        if h.refuse:
            self._intake.refuse[list(self._intake.ours)] = h.refuse

    def _draw_domain(self) -> None:
        """Draw this episode's plant + sensor parameters and hand each to its owner.

        The three grandchildren of the domain stream are separated by CONSUMPTION RATE, not
        by taste: the episode draw is one shot at reset, the overrun model draws every
        control tick, and the sensor model draws every tick per robot. Sharing one stream
        would make the plant depend on how long the previous episode ran."""
        cfg = self._config
        if cfg.dr.enabled:
            if self._rng_domain is None:
                raise RuntimeError("domain stream not spawned")
            rng_param, rng_tick, rng_obs = self._rng_domain.spawn(3)
            self._domain = sample_domain(
                cfg.robot_params, cfg.dr, cfg.observation, rng_param, self._n
            )
        else:
            self._domain = nominal_domain(cfg.robot_params, cfg.observation, self._n)
            rng_tick = None
            rng_obs = self._rng_domain.spawn(1)[0] if self._rng_domain is not None else None
        if cfg.handicaps.delay_ticks is not None:
            self._domain.latency_ticks[list(self._intake.ours)] = cfg.handicaps.delay_ticks
        self._apply_mass_properties(self._domain)
        self._drivetrain.set_domain(self._domain, rng_tick)
        self._observe.set_domain(self._domain, rng_obs)

    def _apply_mass_properties(self, domain: DomainSample) -> None:
        """Write the sampled mass and yaw MOI into the compiled model.

        ixx/iyy are SCALED from the compiled values rather than recomputed from
        RobotParams: the MJCF carries them to six decimals, so recomputing would perturb
        them in the eighth digit even for a nominal draw and the "randomization off is bit
        identical" contract would hold only by luck. Scaling by mass/nominal_mass is exactly
        the same box (model._add_robot's inertia is linear in mass) and is the identity at
        ratio 1.0. mj_setConst then recomputes every derived constant that depends on them
        -- body_subtreemass and the invweight0 terms the contact solver's reference scaling
        reads -- so a robot whose mass changed does not keep the old contact stiffness."""
        for i, bid in enumerate(self._body_ids):
            m = float(domain.mass[i])
            ratio = m / float(self._nominal_mass[bid])
            self._model.body_mass[bid] = m
            self._model.body_inertia[bid, 0] = self._nominal_inertia[bid, 0] * ratio
            self._model.body_inertia[bid, 1] = self._nominal_inertia[bid, 1] * ratio
            self._model.body_inertia[bid, 2] = float(domain.moi[i])
        off_nominal = not (
            np.array_equal(self._model.body_mass, self._nominal_mass)
            and np.array_equal(self._model.body_inertia, self._nominal_inertia)
        )
        # Recompute only when the model is (or was) off its compiled values: mj_setConst is
        # not free, and a non-randomized run must not pay for a feature it does not use.
        if off_nominal or self._const_stale:
            mujoco.mj_setConst(self._model, self._data)
        self._const_stale = off_nominal

    def start_match(self) -> None:
        """Begin the match from the current Sim tick (DESIGN §4). No-op if already running
        or finished. In practice_mode this is triggered by the M key / --auto-start; with
        practice_mode off the match is already running from reset.

        Releases any STAGED preloads into transit (B1 fix): preloads are held at rest in
        PRE_MATCH so they don't self-fire before the match; at match start they begin transit
        and the AUTO volley fires under the AUTO banner ~one transit_time in."""
        if self._match_running or (self._fsm is not None and self._fsm.tick >= 0):
            return
        self._match_running = True
        self._match_start_tick = self._tick
        # Kick off the staged preloads' transit from this tick (the AUTO volley begins now).
        self._intake.release_staged(self._tick)

    @property
    def match_running(self) -> bool:
        return self._match_running

    @property
    def _starts_disabled(self) -> bool:
        m = self._config.match
        return m.practice_mode and not m.practice_drive

    @property
    def disabled_before_match(self) -> bool:
        """Every robot is disabled: the match has not started and practice driving is off."""
        waiting = not self._match_running and (self._fsm is None or self._fsm.tick < 0)
        return self._starts_disabled and waiting

    @property
    def paused(self) -> bool:
        """Between AUTO and TELEOP, when every robot is disabled."""
        return self._match_running and self._fsm is not None and self._fsm.paused

    @property
    def fouls(self) -> fouls.Book:
        """Every robot's penalties and cards so far, in world 0 (`core.fouls`)."""
        return self._fouls

    @property
    def fsm(self) -> MatchFSM | None:
        """The match FSM (read access for HUD / tests)."""
        return self._fsm

    def step(self, controls: Controls) -> State:
        """Advance EXACTLY one 50 Hz control tick = `substeps` physics substeps
        (DESIGN §3.1).

        Per-tick order (DESIGN §3.7, §4):
          1. Advance the match FSM to this tick (BEFORE controls are applied) so the
             phase/hub schedule and game-data latch reflect the instant the shot legality
             and gating are evaluated at.
          2. Phase-gate the controls: during AUTO every robot runs its auton (idle-auton
             robots are zeroed; real autons pass through the app-supplied commands); at
             match end human-source robots are zeroed (FMS parity, manual p64).
          3. Abstracted shooting (reads the pre-motion pose the shot is taken from):
             validity + flight scheduling + arrival scoring + recirculation.
          4. Drivetrain substeps + physics.
          5. Intake capture/extake state machine (once per tick).
          6. Scripted human-player chute-release policy.
        """
        if controls.chassis.shape != (self._n, 3):
            raise ValueError(f"controls.chassis shape {controls.chassis.shape} != ({self._n}, 3)")

        # Per-tick event collection (DESIGN §6 recording stream). Additive: the FSM /
        # shooting already PRODUCE these events; we just retain this tick's batch so a
        # recorder can read them via `last_events`. No effect on physics or RNG order.
        self._last_events = []
        self._fouls.calls_n[:] = 0
        # Fuel-state snapshot BEFORE this tick's intake, to synthesize capture/extake
        # events (the intake system does not emit its own — diffing is display-free).
        fuel_state_before = self._fuel.state.copy()
        fuel_owner_before = self._fuel.owner.copy()

        # 1) Advance the match FSM to the current enabled-time tick.
        self._last_events.extend(self._advance_fsm())
        # FUEL_SCORED/FUEL_MISSED are emitted by register_fuel_arrival() DURING the
        # shooting phase below -- after update() already flushed this tick's batch --
        # so they land in the FSM's cumulative log but not in any batch. Remember the
        # log length now and pick up the stragglers after shooting so the recording
        # events table matches docs/recording_schema.md.
        fsm_events_before = len(self._fsm.events) if self._fsm is not None else 0

        # 2) Phase-gate the human-source controls.
        gated = self._stop_broken_intakes(self._gate_controls(controls))

        # 3) Mechanism (pre-motion pose), mechanism rebuild. The intake capture + flow-through
        # path advance runs FIRST and produces FireRequests (front balls that finished transit
        # with a clear path). The abstracted shooter then fires those requests. Both read the
        # pre-motion pose (the pose the shot legality is evaluated at — matching the old
        # shooting order). Scheduling runs on the free-running Sim tick (monotonic, for
        # recording alignment + determinism); scoring is assessed on ENABLED time via
        # match_start_tick, gated on the match running (B2): a pre-match auto-fire flies +
        # recirculates for the visuals but scores nothing.
        pose4_pre = self._robot_pose4()
        intake_flags = np.asarray(gated.intake_active, dtype=bool)
        # PRE_MATCH practice un-stage (B1): preloads are STAGED (held) before the match so
        # they don't self-fire. But if the driver actively runs the intake in PRE_MATCH, that
        # un-stages the preloads into normal transit — practice is practice (a driver testing
        # the mechanism pre-match should see it feed + fire). Once the match starts,
        # start_match already released them, so this only bites in PRE_MATCH.
        if not self._match_running and bool(intake_flags.any()) and self._intake.has_staged():
            self._intake.unstage_all(self._tick)
        # Mechanism-enabled mask. A robot's flow-through path neither advances nor auto-fires
        # when it is DISABLED: (a) fully control-gated this period (post-match human), OR
        # (b) an idle-auton robot during AUTO (it opts OUT of AUTO activity entirely — no
        # drive AND no auto-fire, so its preloads stay put; this is the "sit out AUTO"
        # semantics). Outside AUTO, an idle-auton robot's mechanism runs normally (TELEOP).
        enabled = ~self._gate_mask
        if self._fsm is not None and self._match_running and self._fsm.state is MatchState.AUTO:
            enabled = enabled & ~self._auton_is_idle
        # AUTO wrist pose, exactly the two branches of IntakeCommand.execute (lines 62-84):
        # button held -> BOTTOM and the roller runs; button released -> the alternate raise
        # location and the roller stops. Nothing anywhere consults what is in the path — the
        # arm comes up the moment the button is released whether or not the robot is carrying
        # a ball, because the index that moves the ball on is a different motor on a different
        # command. The old `| holding fuel` term kept the intake deployed for the whole
        # transit, which is a pose the hardware never adopts and which fouls the BUMP.
        # Idle is MID (the default alternateRaiseLocation), not TOP: TOP is the deliberate
        # stow, and it is the one pose that fouls the trench (u_trench_safe = 0.175 < u_top).
        # Capture is gated on where the arm ACTUALLY is, and the MID -> BOTTOM transit is
        # committed travel.
        wp = self._wrist_p
        auto_sp = np.where(intake_flags, wp.u_bottom, wp.u_mid)
        cmd = self._wrist_cmd(gated)
        disabled = self.disabled_before_match or self.paused
        if not disabled:
            self._wrist.command(
                np.select(
                    [cmd == WRIST_CMD_BOTTOM, cmd == WRIST_CMD_MIDDLE, cmd == WRIST_CMD_TOP],
                    [wp.u_bottom, wp.u_mid, wp.u_top],
                    default=auto_sp,
                ),
                wp,
            )
            self._wrist.advance(TICK_DT, wp)
        self._wrist_down = self._wrist.deployed(wp)
        # A robot without storage has no way to hold a ball: letting go of the trigger, or of the
        # intake, stops new balls, and the path and the shooter run on until the last one is out.
        shoot = np.asarray(gated.shoot, dtype=bool)
        flows = self._intake.flows
        shut = flows & ~shoot if self._config.shooting.manual_fire else np.zeros_like(flows)
        fire_requests = self._intake.tick(
            self._data,
            self._tick,
            pose4_pre,
            intake_flags & self._wrist_down & ~shut,
            np.asarray(gated.extake, dtype=bool),
            enabled,
            self._rng,
            self._robot_planar_vel(),
            self._wrist.u,
        )
        self._last_intake_active = intake_flags.copy()

        if self._fsm is not None:
            self._last_events.extend(
                self._shooting.tick(
                    self._data,
                    self._tick,
                    pose4_pre,
                    fire_requests,
                    shoot | (flows if gated.hold is None else flows & ~gated.hold),
                    self._fsm,
                    self._rng_shooting,
                    match_running=self._match_running,
                    match_start_tick=self._match_start_tick,
                    yaw_rate=self._yaw_rates(),
                    vel=self._robot_planar_vel(),
                    aim=gated.aim,
                    seen=self._observe.observation().vel,
                    powered=not disabled,
                )
            )
            # Straggler FSM events emitted during shooting (FUEL_SCORED/FUEL_MISSED
            # from register_fuel_arrival) -> same-tick recording batch.
            self._last_events.extend(self._fsm.events[fsm_events_before:])

        # 3b) The intake collider follows the wrist. Written into mjModel BEFORE the
        # substeps, so a dumped XML no longer reflects the live model (the XML carries the
        # BOTTOM pose, which is where reset() leaves the arm).
        self._update_intake_collider()

        # 3c) The pack. Everything commanded above draws from the same battery the four
        # drive modules do, so the accessory total is assembled AFTER the mechanisms have
        # been commanded and BEFORE the substeps that spend it. Without this the drivetrain
        # is the only load on the bus and no combination of commands can brown the robot out.
        self._update_accessory_current(gated, intake_flags, enabled)

        # 4) Latency queue advances once per control tick; physics substeps.
        effective = self._drivetrain.begin_tick(gated.chassis)
        self._last_controls = effective.copy()
        self._pre_planar_vel = self._robot_planar_vel()
        self._pre_vel3, self._pre_omega3, self._pre_xpos = self._robot_twist()
        for i in range(self._n):
            qa = self._qpos_adr[i]
            self._pre_free_qpos[i] = self._data.qpos[qa : qa + 7]

        self._advance_physics(effective)

        # Clear applied forces so a subsequent forward() doesn't double-count.
        self._data.xfrc_applied[:] = 0.0

        # 5a) Intake damage + trench strike, both read off the post-physics state. Damage
        # accrues from the contacts the intake collider actually made; the trench is the
        # one interaction deliberately kept OUT of the solver (see _check_trench_strike).
        self._accumulate_intake_damage()
        self._check_trench_strike()

        # 5b) Synthesize capture/extake/dribble events from the fuel-state diff (DESIGN §6).
        # Purely a read-side derivation of transitions the mechanism already performed.
        self._collect_intake_events(fuel_state_before, fuel_owner_before)

        # 5c) Balls that left the field go back to the human player. Before the chute
        # policy: on the old field one can be fed back the same tick it is recovered, on the
        # corrected one, which lets balls through at the floor, it takes the player a while.
        empty = [not chute for chute in self._fuel.chutes]
        at = self._fuel.positions(self._data).copy()
        gone = self._fuel.recover_out_of_bounds(self._data)
        self._check_ejected(gone, at)
        if gone and self._field.opening_flats:
            for end in (0, 1):
                if empty[end] and self._fuel.chutes[end]:
                    self._chute_cd[end] = max(self._chute_cd[end], self._chute_interval)

        # 6) Scripted human-player chute policy.
        self._chute_policy()

        # 6b) Fouls, on the post-physics pose so they reflect where the robots ended this tick.
        if self._old:
            self._check_g403()
        else:
            self._watch_fouls(np.asarray(gated.chassis, dtype=float))

        # 6c) Held balls are drawn at their place in the intestine queue, on the pose the
        # robot actually ended the tick at. After the chute policy so a ball fed this tick
        # and captured next one is never placed twice.
        self._intake.place_carried(self._data, self._robot_pose4(), self._robot_planar_vel())

        # 7) Kinematic visual-joint articulation (build step 5, DESIGN §3.4). No-op when
        # the model has no visual meshes; otherwise position-sets the turret + wrist
        # display joints from core mechanism state (display-free — writes qpos only).
        self._update_visual_joints()

        self._tick += 1
        st = self.state()
        # 8) Sensor model, on the post-physics truth (DESIGN §3.5). Physics never reads it.
        self._observe.tick(st.robot_pose, st.robot_vel[:, [0, 1, 5]])
        return st

    def _advance_physics(self, effective: np.ndarray) -> None:
        fast = None if hooked(self._drivetrain) else self._fast
        watched = mujoco.mj_step is not _MJ_STEP
        self._hits_n[0] = 0
        if fast is not None and not watched:
            fast.run(effective, self._dt, self._substeps)
            return
        for _ in range(self._substeps):
            if fast is not None:
                fast.run(effective, self._dt, 1, move=False)
            else:
                self._drivetrain.apply_substep(self._data, effective, self._dt)
                self._intake.apply_substep(self._data, self._dt)
            if self._carpet is not None:
                self._carpet.before()
            mujoco.mj_step(self._model, self._data)
            if self._carpet is not None:
                self._carpet.after()
            if not self._old:
                self._note_hits()

    def _advance_fsm(self) -> list:
        """Advance the match FSM to the enabled-time tick for the current Sim tick. The FSM
        runs on enabled time offset from the Sim's free-running tick by the match start; it
        clamps at match end so late arrivals still assess through the FSM. Returns the list
        of MatchEvents emitted this tick (empty when not ticking) for the recording stream."""
        if self._fsm is None or not self._match_running:
            return []
        match_tick = self._tick - self._match_start_tick
        # Advance the FSM one tick per Sim tick while the match is live; once past match
        # end, stop ticking (arrivals within the post-match grace window still register via
        # register_fuel_arrival, which is time-based, not tick-driven).
        if match_tick > self._fsm.end_tick:
            self._match_running = False
            return []
        return self._fsm.update(match_tick)

    def _collect_intake_events(self, state_before: np.ndarray, owner_before: np.ndarray) -> None:
        """Synthesize CAPTURE / EXTAKE events from the fuel-state diff over this tick.

        The intake state machine (intake.py) transitions balls IN_PLAY<->HOPPERED but does
        not emit events; the recorder needs them (DESIGN §6). We derive them read-only from
        the before/after ``FuelState`` arrays — no physics, no RNG. A ball that became
        HOPPERED is a CAPTURE (owner = the new owner); a ball that left HOPPERED for IN_PLAY
        this tick (and was not a recirculation/shot, which the shooting events already cover)
        is an EXTAKE. Shot-driven HOPPERED->IN_FLIGHT is covered by the shooting stream."""
        from pwrdrive.core.fuel import FuelState

        after = self._fuel.state
        owner_after = self._fuel.owner
        captured = (state_before == FuelState.IN_PLAY) & (after == FuelState.HOPPERED)
        extaked = (state_before == FuelState.HOPPERED) & (after == FuelState.IN_PLAY)
        if captured.any():
            for b in np.nonzero(captured)[0]:
                self._last_events.append(
                    _IntakeEvent(int(self._tick), int(owner_after[b]), "CAPTURE", (int(b),))
                )
        if extaked.any():
            for b in np.nonzero(extaked)[0]:
                self._last_events.append(
                    _IntakeEvent(int(self._tick), int(owner_before[b]), "EXTAKE", (int(b),))
                )

    @property
    def last_events(self) -> list:
        """The event batch produced during the most recent ``step`` (DESIGN §6 recording
        stream): MatchEvents + ShotEvents + synthesized CAPTURE/EXTAKE events. Read-only;
        the recorder consumes this after each step. Empty before the first step."""
        return getattr(self, "_last_events", [])

    def _gate_controls(self, controls: Controls) -> Controls:
        """Phase gating (DESIGN §4). New AUTO semantics: every robot runs an AUTONOMOUS
        routine during AUTO (so a human robot no longer freezes for the first 20 s), then
        the driver takes over at TELEOP. The gate therefore acts per-period on a per-robot
        mask, not by zeroing all human input in AUTO:

          * AUTO: a robot whose ``auton = "idle"`` truly stands still, so its commands are
            zeroed. A robot with a real auton passes through the (app-supplied) auton
            commands unchanged — the CONTROLS RECORDED are the auton controls that were
            applied, keeping recordings re-simulation-faithful. With
            ``match.strict_auto_lockout`` (FMS parity) human input is ignored in AUTO
            because the app feeds the auton source (never the human source) for every
            robot during AUTO; the idle-auton zero here is the belt-and-braces guarantee
            that an idle-auton human robot cannot drive in AUTO. With the lockout OFF
            (the sandbox default) a HUMAN-teleop robot is exempt from the idle-auton
            zeroing: the human drives through AUTO and their commands pass through.
          * POST_MATCH: robots disable at match end -> human-source robots are zeroed.
          * PRE_MATCH: everything passes through (free driving), unless
            ``match.practice_drive`` is off: then every robot is zeroed, and brakes to rest.
          * The 3 s between AUTO and TELEOP: every robot is zeroed.
        """
        # Default: every robot's mechanism is enabled (path advances + auto-fires). A robot
        # whose controls are fully zeroed this period is DISABLED — its flow-through mechanism
        # also halts (a disabled robot does not auto-fire its preloads). ``_gate_mask`` records
        # the disabled set for the mechanism gate in step().
        self._gate_mask = np.zeros(self._n, dtype=bool)
        if self._fsm is None:
            return controls
        state = self._fsm.state
        post_match = state is MatchState.POST_MATCH and (self._match_running or self._fsm.tick >= 0)
        in_auto = self._match_running and state is MatchState.AUTO and not self.paused

        # Build the per-robot zero mask for this period.
        if in_auto:
            # Idle-auton robots stand still in AUTO — EXCEPT a human-teleop robot when
            # the sandbox lockout is off (match.strict_auto_lockout = false): the human
            # drives through AUTO, so their input must pass through (DESIGN §4).
            if self._config.match.strict_auto_lockout:
                mask = self._auton_is_idle
            else:
                mask = self._auton_is_idle & ~self._is_human
        elif post_match:
            mask = self._is_human  # driver control disabled at match end.
        elif self.disabled_before_match or self.paused:
            mask = np.ones(self._n, dtype=bool)
        else:
            return controls  # TELEOP / PRE_MATCH: pass through.

        self._gate_mask = mask.copy()
        if not bool(mask.any()):
            return controls
        gated = Controls(
            schema=controls.schema,
            chassis=controls.chassis.copy(),
            intake_active=np.asarray(controls.intake_active, dtype=bool).copy(),
            extake=np.asarray(controls.extake, dtype=bool).copy(),
            shoot=np.asarray(controls.shoot, dtype=bool).copy(),
            wrist_cmd=self._wrist_cmd(controls).copy(),
        )
        gated.chassis[mask] = 0.0
        gated.intake_active[mask] = False
        gated.extake[mask] = False
        gated.shoot[mask] = False
        gated.wrist_cmd[mask] = WRIST_CMD_AUTO
        if controls.aim is not None:
            gated.aim = np.array(controls.aim, dtype=float)
            gated.aim[mask] = np.nan
        gated.hold = controls.hold
        return gated

    def _stop_broken_intakes(self, controls: Controls) -> Controls:
        """Nothing comes in or out through a destroyed intake. The arm still moves when told to, and
        balls already inside go on to the shooter."""
        if self._old or not self._intake_destroyed.any():
            return controls
        out, works = copy.copy(controls), ~self._intake_destroyed
        out.intake_active = np.asarray(controls.intake_active, dtype=bool) & works
        out.extake = np.asarray(controls.extake, dtype=bool) & works
        return out

    @property
    def _chute_interval(self) -> int:
        return max(1, int(round(self._config.chute.release_interval / TICK_DT)))

    def _chute_policy(self) -> None:
        """Scripted human-player chute release (DESIGN §3.6, task deliverable 4). While a
        chute is non-empty and an alliance robot is within `trigger_radius` of that outpost,
        feed one ball per `release_interval` (seeded release velocity via fuel.release_chute
        drawing from the chute child stream). Deterministic: outposts in fixed order."""
        cc = self._config.chute
        if not cc.enabled or self._rng_chute is None:
            return
        np.maximum(self._chute_cd - 1, 0, out=self._chute_cd)
        outposts = self._field.raw.get("outposts", [])
        pose4 = self._robot_pose4()
        for outpost in (0, 1):
            if not self._fuel.chutes[outpost] or self._chute_cd[outpost] > 0:
                continue
            if outpost >= len(outposts):
                continue
            o = outposts[outpost]
            oa = str(o.get("alliance", ""))
            ox, oy = o["center"]
            # Trigger if any robot of this outpost's alliance is within the radius.
            triggered = False
            for i in range(self._n):
                if self._robot_alliance_name[i] != oa:
                    continue
                if float(np.hypot(pose4[i, 0] - ox, pose4[i, 1] - oy)) <= cc.trigger_radius:
                    triggered = True
                    break
            if triggered:
                self._fuel.release_chute(self._data, outpost, self._rng_chute)
                self._chute_cd[outpost] = self._chute_interval

    def _check_ejected(self, balls: list[int], at: np.ndarray) -> None:
        if not self._match_running:
            return
        for ball in balls:
            tick, robot, at_hub = self._shooting.last_launch.pop(ball, (0, -1, False))
            if robot >= 0 and not fouls.through_the_outpost(self._foul_rules, *at[ball]):
                fouls.ejected(self._fouls, self._foul_rules, 0, robot, int(self._sides[robot]),
                              (self._tick - tick) * TICK_DT, at_hub)  # fmt: skip

    def _watch_fouls(self, command: np.ndarray) -> None:
        """`fouls.tick` on this tick's contacts, and its penalties into the score and the events."""
        if self._fsm is None or not self._foul_rules.on or not self._n:
            return
        n, con = self._n, self._data.contact
        party = self._geom_party[con.geom[: self._data.ncon][con.dist[: self._data.ncon] <= 0.0]]
        touch = np.zeros((n, n), bool)
        for a, b in (party.T, party.T[::-1]):
            both = (a >= 0) & (b >= 0) & (a != b)
            touch[a[both], b[both]] = True
        pose = np.ascontiguousarray(self._robot_pose4()[:, [0, 1, 3]])
        q = np.array([self._data.qpos[a + 3 : a + 7] for a in self._qpos_adr])
        arm = self._model.geom_pos[self._intake_geom, 0] + INTAKE_RADIUS - self._bumper_hx
        state = self._fsm.state
        fouls.tick(
            self._fouls, self._foul_rules, 0, n,
            self._match_running and not self.paused and state is not MatchState.POST_MATCH,
            state is MatchState.AUTO, self._fsm.t, self._sides, pose, self._robot_planar_vel(),
            np.ascontiguousarray(command[:, :2]), touch, arm,
            1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2), self._fuel.owner,
        )  # fmt: skip
        for kind, robot, other, points, card in self._fouls.calls[0, : self._fouls.calls_n[0]]:
            side = self._robot_alliance[robot]
            level = FoulLevel.MAJOR if points == fouls.MAJOR else FoulLevel.MINOR
            if points:
                self._fsm.score.register_foul(side.opponent, level)
            data = (
                fouls.KINDS[kind], int(robot), side.value, int(other), int(points),
                ("NONE", "YELLOW", "RED")[card],
            )  # fmt: skip
            self._last_events.append(MatchEvent(self._tick, self._fsm.t, EventType.FOUL, data))

    def _check_g403(self) -> None:
        """What `match.rules = "old"` has of G403 (DESIGN §3.7, manual G403). During AUTO, a robot
        whose bumper box is FULLY across the center line onto the OPPONENT's side is a MAJOR
        foul: 15 points credited to the opponent (of the crossing robot), once per robot per AUTO.

        "Fully past" uses the robot's rotated-bumper world AABB: a BLUE robot (own side is
        low x) is fully past when its AABB x-min > center_x; a RED robot (own side is high x)
        is fully past when its AABB x-max < center_x. A partial overlap of the center line
        (bumper straddling it) is not a violation. The per-robot latch keeps it to one foul
        per AUTO; per-contact escalation is intentionally out of scope (documented). Only
        assessed while the match is running and the FSM is in AUTO."""
        if self._fsm is None or not self._match_running or self._fsm.state is not MatchState.AUTO:
            return
        pose4 = self._robot_pose4()
        cx = self._center_x
        for i in range(self._n):
            if self._g403_fouled[i]:
                continue
            rx, _, _, yaw = pose4[i]
            c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
            # Half-extent of the rotated bumper box along world x.
            ax = self._bumper_hx * c + self._bumper_hy * s
            fully_past = (
                (rx - ax) > cx if self._robot_alliance[i] is Alliance.BLUE else (rx + ax) < cx
            )
            if not fully_past:
                continue
            # MAJOR foul credited to the OPPONENT of the crossing robot.
            opponent = self._robot_alliance[i].opponent
            self._fsm.score.register_foul(opponent, FoulLevel.MAJOR)
            self._g403_fouled[i] = True
            self._last_events.append(
                MatchEvent(
                    self._tick,
                    self._fsm.t,
                    EventType.G403_FOUL,
                    data=(i, self._robot_alliance[i].value, opponent.value),
                )
            )

    def _wrist_cmd(self, controls: Controls) -> np.ndarray:
        """The per-robot wrist setpoint code, defaulting every robot to AUTO when a caller
        built a pre-V3 ``Controls`` without the field."""
        cmd = np.asarray(getattr(controls, "wrist_cmd", ()), dtype=np.int8)
        if cmd.shape != (self._n,):
            return np.full(self._n, WRIST_CMD_AUTO, dtype=np.int8)
        return cmd

    def _update_accessory_current(
        self, gated: Controls, intake_flags: np.ndarray, enabled: np.ndarray
    ) -> None:
        """Sum this tick's non-drivetrain pack load and hand it to the drivetrain.

        Roller and wrist are hard-coupled on hardware (IntakeCommand.execute sets BOTTOM and
        spins the roller in the same branch), so the roller flag is the intake/extake command
        itself and not the wrist pose.

        The flywheel is commanded up whenever the robot is enabled, which is what the logs
        show: Shooter/VelocityRPM never reaches zero while enabled, and its per-log median
        (1503 vs 2355 RPM) is most of the 0.38 V that separates the two logs' idle buses.

        The climber has no command anywhere in this sim and is not going to get one. It is
        active on 14.1% of all logged samples at a 15.6 A median, so it enters as that
        duty-weighted mean over ENDGAME — a standing load, deterministic, no RNG.
        """
        fired = {ShotResult.FIRED.value}
        self._shots_this_tick[:] = 0.0
        for ev in self._last_events:
            if getattr(ev, "kind", None) in fired:
                self._shots_this_tick[ev.robot] += 1.0

        period = self._fsm.period if self._fsm is not None else None
        flywheel_i = step_flywheel(
            self._flywheel, enabled, self._shots_this_tick, self._power_p, TICK_DT
        )
        indexing = np.array(
            [
                any(s is PathState.MOVING for s in self._intake.path_occupancy(i))
                for i in range(self._n)
            ],
            dtype=bool,
        )
        self._accessory_a[:] = accessory_current(
            wrist_u=self._wrist.u,
            wrist_w=self._wrist.w,
            wrist_p=self._wrist_p,
            roller_on=enabled & (intake_flags | np.asarray(gated.extake, dtype=bool)),
            indexing=enabled & indexing,
            flywheel_i=flywheel_i,
            climbing=np.full(self._n, period is Period.ENDGAME) & enabled,
            state=self._flywheel,
            p=self._power_p,
            dt=TICK_DT,
        )
        self._drivetrain.set_accessory_current(self._accessory_a)

    def power_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(accessory amps, flywheel RPM, bus V, browned-out) as (N,) arrays.

        Debug + validation accessor for the pack, alongside ``module_drive_state``. Not part
        of ``State``: nothing in the recording schema carries a bus channel yet."""
        vbus, browned, _ = self._drivetrain.power_state()
        return self._accessory_a.copy(), self._flywheel.rpm.copy(), vbus, browned

    def brownout_count(self) -> np.ndarray:
        """(N,) brownout trips since ``reset``."""
        return self._drivetrain.power_state()[2]

    def _update_intake_collider(self) -> None:
        """Rewrite each robot's intake collider pose in ``mjModel`` from its wrist angle.

        The collider is a massless OBB on the robot's own body, so this is a kinematic
        write, not an actuator: no joint, no mass, no servo fighting a contact. The wrist
        tip moves at most ~2.2 mm per 4 ms substep at the measured peak rate (0.23 rot/s),
        so per-CONTROL-tick placement cannot tunnel through anything."""
        for i in range(self._n):
            gid = int(self._intake_geom[i])
            if gid < 0:
                continue
            pos, quat = intake_collider_pose(float(self._wrist.u[i]), self._box_hz)
            self._model.geom_pos[gid] = pos
            self._model.geom_quat[gid] = quat
        for i, gids in self._our_intake_geoms.items():
            u = float(self._wrist.u[i])
            shapes = our_intake_geoms(self._config.our_intake, u, self._box_hz)
            for gid, shape in zip(gids, shapes, strict=True):
                _, self._model.geom_pos[gid], self._model.geom_quat[gid] = shape

    def _arm_contacts(self) -> np.ndarray:
        n = int(self._data.ncon)
        if not n or not self._intake_geom_set.size:
            return _NO_CONTACTS
        g1, g2 = self._data.contact.geom1[:n], self._data.contact.geom2[:n]
        return np.flatnonzero(
            np.isin(g1, self._intake_geom_set) | np.isin(g2, self._intake_geom_set)
        )

    def _normal_push(self, ci: int) -> float:
        force = np.zeros(6)
        mujoco.mj_contactForce(self._model, self._data, ci, force)
        return abs(float(force[0]))

    def _note_hits(self) -> None:
        """Add the impulses of one physics step on the arms to the tick's."""
        for ci in self._arm_contacts():
            con, n = self._data.contact[int(ci)], int(self._hits_n[0])
            pair = int(con.geom1), int(con.geom2)
            rows = (r for r in range(n) if tuple(self._hits[r, :2]) == pair)
            r = next(rows, n)
            if r == len(self._hits):
                continue
            if r == n:
                self._hits_n[0] += 1
                self._hits[r] = *pair, *con.frame[:3], *con.pos, 0.0
            self._hits[r, 8] += self._normal_push(int(ci)) * self._dt

    def _tick_hits(self):
        """(geom, geom, normal, point, impulse) of what touched an arm in this tick."""
        if not self._old:
            for row in self._hits[: self._hits_n[0]]:
                yield int(row[0]), int(row[1]), row[2:5], row[5:8], float(row[8])
            return
        for ci in map(int, self._arm_contacts()):
            con = self._data.contact[ci]
            normal, at = (np.asarray(v, dtype=np.float64) for v in (con.frame[:3], con.pos))
            yield int(con.geom1), int(con.geom2), normal, at, self._normal_push(ci) * TICK_DT

    def _accumulate_intake_damage(self) -> None:
        """Grade every contact the intake collider is making and accrue damage severity.

        Per contact EPISODE (a run of consecutive ticks on the same geom pair), severity is
        the closing speed at onset — squared, because energy breaks aluminium, not momentum
        — gated by the normal impulse of its first ``HIT_TICKS`` ticks::

            severity(J) = clip(((v_n - v_free) / (v_break - v_free))^2, 0, 1) * min(1, J/J_break)
                          for v_n > v_free and J > J_min, else 0

        Closing speed is read from the PRE-tick velocity: by the time a contact appears in
        ``data.contact`` the substeps that resolve it have already bled the approach speed
        off. The impulse is the solver's normal force summed over every physics step, and it is
        what separates a glancing tap from a full-body slam. Hits add up over a match.

        This is the design's formula (docs/intake_damage_and_trench.md §3.2) accrued
        INCREMENTALLY rather than emitted at episode close: severity(J) is monotone in J, so
        crediting the delta each tick totals to the same number while keeping the signal
        live for a reward function that never sees the robot back off.

        Intaking against a wall is free by construction — ``impact_v_free`` = 1.2 m/s sits
        just above ``IntakeConfig.capture_v_good`` = 1.1 m/s, the top of the full-rate
        capture band — and it is free without an impulse threshold doing the work, which is
        why leaning on a wall forever costs nothing however long the lean lasts."""
        for g1, g2, normal, at, impulse in self._tick_hits():
            for own, other in ((g1, g2), (g2, g1)):
                victim = self._intake_to_robot.get(own, -1)
                if victim >= 0:
                    self._grade_contact((victim, other), victim, other, normal, at, impulse)
        for key in [k for k, ep in self._impact_episodes.items() if ep.tick != self._tick]:
            del self._impact_episodes[key]
        np.logical_or(
            self._intake_destroyed, self._intake_damage >= 1.0, out=self._intake_destroyed
        )

    def _grade_contact(
        self, key: tuple[int, int], victim: int, other: int, n: np.ndarray, cpos: np.ndarray,
        impulse: float,
    ) -> None:  # fmt: skip
        mc = self._config.mechanism
        aggressor = self._box_to_robot.get(other, self._intake_to_robot.get(other, -1))
        if self._intake_destroyed[victim] and not self._old:
            return
        ep = self._impact_episodes.get(key)
        if ep is None:
            # Contact normal in the contact frame's first row; the field is static, so the
            # relative velocity against a wall is just the robot's own. Read in 3D: the
            # projection onto the renormalised IN-PLANE normal reads a 15 deg BUMP ramp as a
            # head-on hit at full ground speed and a flat landing as no hit at all. Against
            # another robot the normal is horizontal and the two agree.
            norm = float(np.linalg.norm(n))
            rel = self._point_vel(victim, cpos)
            if aggressor >= 0:
                rel = rel - self._point_vel(aggressor, cpos)
            v_n = abs(float(rel @ (n / norm))) if norm > 1e-9 else float(np.linalg.norm(rel))
            # JACKED: static field geometry bearing on the intake through a near-vertical
            # normal, i.e. the arm levered against its own travel by something it should have
            # been above — the BUMP, and nothing else on this field. A wall or another robot
            # loads it horizontally and stays on the closing-speed path, which is what keeps
            # leaning on a wall free however long it lasts.
            jacked = aggressor < 0 and abs(float(n[2]) / norm) >= _JACK_NZ if norm > 1e-9 else False
            ep = _ImpactEpisode(v_n=v_n, j=0.0, credited=0.0, began=self._tick,
                                tick=self._tick, jacked=jacked)  # fmt: skip
            self._impact_episodes[key] = ep
            if v_n > mc.impact_v_free:
                self._intake_impacts[victim] += 1
                self._last_events.append(
                    _IntakeEvent(
                        int(self._tick),
                        int(victim),
                        "INTAKE_IMPACT",
                        (
                            int(victim),
                            int(aggressor),
                            int(round(self._config.robot_params.mass * v_n)),
                        ),
                    )
                )
        ep.tick = self._tick
        if self._old or ep.jacked or self._tick - ep.began < fouls.HIT_TICKS:
            ep.j += impulse
        if ep.jacked:
            severity = self._jack_severity(ep.j)
        elif ep.v_n <= mc.impact_v_free:
            return
        else:
            # Effective mass: the whole robot against static field geometry, half of it when
            # the other party is a robot free to be shoved. Both scale with RobotParams.mass,
            # which has never been weighed (docs/intake_damage_and_trench.md §3.3).
            m_eff = self._config.robot_params.mass * (0.5 if aggressor >= 0 else 1.0)
            if ep.j <= m_eff * mc.impact_v_free:
                return
            v_ref, j_ref = self._config.breaking_hit
            span = max(v_ref - mc.impact_v_free, 1e-6)
            speed = min(((ep.v_n - mc.impact_v_free) / span) ** 2, 1.0)
            severity = speed * min(1.0, ep.j / j_ref)
        delta = severity - ep.credited
        if delta > 0.0:
            if aggressor >= 0:
                by_arm = int(other in self._intake_to_robot)
                whole = 1.0 - float(self._intake_damage[victim])
                self._fouls.harm[0, victim, aggressor, by_arm] += min(delta, whole)
            self._intake_damage[victim] += delta
            ep.credited = severity

    def _jack_severity(self, j: float) -> float:
        """Damage from one JACKING episode — field geometry bearing up on the underside of a
        deployed intake, which is the BUMP and nothing else on this field.

        Graded on IMPULSE, not on closing speed, because it is not an impact: the arm meets a
        15 deg ramp at 0.34-0.68 m/s however fast the robot is going, so the speed formula
        reads every crossing as free. It is a plow — a polycarbonate roller on a
        back-drivable 80:1 arm levered up by a 57 kg robot, which is what puts 74-125 A
        back-drive transients through the wrist (docs/intake_damage_and_trench.md §3.4).

        The LEVEL is calibrated to a RATE. See MechanismConfig.bump_strikes_to_destroy."""
        mc = self._config.mechanism
        n = max(mc.bump_strikes_to_destroy, 1e-6)
        return min(1.0, j / max(mc.bump_strike_j_ref, 1e-6)) / n

    def _check_trench_strike(self) -> None:
        """Raised-intake-vs-trench-ceiling, resolved analytically instead of as a contact.

        A wrist above ``wrist_u_trench_safe`` = 0.175 rot puts the CAD wrist envelope's top
        above the 0.5652 m ceiling — by 29 mm at TOP and 49 mm at the worst point of the
        sweep, which is at u = 0.282, BEFORE top: interference is not monotone in u, so a
        model that only checks the TOP pose is wrong. Below 0.175 the arm clears at every
        angle, so the single threshold is exact rather than conservative.

        The ceiling slabs are deliberately off the intake collision layer. A 29 mm rigid
        interference wedges a free body between two nearly-rigid unilateral constraints —
        carpet below, slab above — and MuJoCo's soft-constraint solver resolves that by
        squirting the body sideways or chattering. There is also no interesting trajectory
        to simulate: an intake that meets the trench structure at speed is destroyed. So the
        strike latches the damage flag and ARRESTS the robot at its pre-tick pose, which is
        what an intake catching on a steel arm does, and it costs one AABB overlap per robot
        per slab with zero solver risk.

        Not modelled, on purpose: the frame's own 0.568 m vs 0.5652 m: 2.8 mm is inside
        build tolerance, the real robot passes, and a 2.8 mm rigid interference is precisely
        where a contact solver produces garbage. ``robot_height`` stays 0.5 m."""
        if not self._ceiling_slabs:
            return
        u_safe = self._wrist_p.u_trench_safe
        struck = False
        for i in range(self._n):
            if float(self._wrist.u[i]) <= u_safe:
                continue
            x0, y0, x1, y1 = self._intake_plan_aabb(i)
            for slab, sx0, sy0, sx1, sy1 in self._ceiling_slabs:
                if x1 <= sx0 or x0 >= sx1 or y1 <= sy0 or y0 >= sy1:
                    continue
                qa, va = self._qpos_adr[i], self._qvel_adr[i]
                self._data.qpos[qa : qa + 7] = self._pre_free_qpos[i]
                self._data.qvel[va : va + 6] = 0.0
                self._intake_damage[i] = max(float(self._intake_damage[i]), 1.0)
                self._intake_destroyed[i] = True
                struck = True
                self._last_events.append(
                    _IntakeEvent(
                        int(self._tick),
                        int(i),
                        "TRENCH_STRIKE",
                        (int(i), slab, int(round(float(self._wrist.u[i]) * 1000))),
                    )
                )
                break
        if struck:
            mujoco.mj_kinematics(self._model, self._data)

    def _intake_plan_aabb(self, i: int) -> tuple[float, float, float, float]:
        """World plan-view AABB of robot ``i``'s intake collider (x0, y0, x1, y1). The
        capsule's axis is the third column of its world rotation."""
        gid = int(self._intake_geom[i])
        cx, cy, _ = self._data.geom_xpos[gid]
        axis = self._data.geom_xmat[gid].reshape(3, 3)[:2, 2]
        ext = np.abs(axis) * INTAKE_HALF_LEN + INTAKE_RADIUS
        return (cx - ext[0], cy - ext[1], cx + ext[0], cy + ext[1])

    def _build_spawn_obstacles(self) -> list[tuple[str, float, float, float, float]]:
        """Solid-obstacle world AABBs for spawn validation (M5), derived from the field data.

        Each entry is ``(name, x_min, y_min, x_max, y_max)``. Scoped to the true "you cannot
        spawn here — this is a typo" no-go zones: the field boundary WALLS and the TRENCH LEG
        columns. Gameplay structures a robot legitimately spawns adjacent to or pressed
        against (HUB / TOWER / OUTPOST / DEPOT) are intentionally NOT treated as spawn
        blockers, and the drive-over BUMP / drive-under trench CEILING are excluded too — the
        goal is to catch a mis-typed pose, not to reject every close spawn. Geometry mirrors
        the MJCF builder so the check matches the actual colliders."""
        raw = self._field.raw
        out: list[tuple[str, float, float, float, float]] = []

        def _add_center_half(name: str, cx: float, cy: float, hx: float, hy: float) -> None:
            out.append((name, cx - hx, cy - hy, cx + hx, cy + hy))

        for e in raw.get("walls", []):
            cx, cy = e["center"]
            half = e["half"]
            _add_center_half(e["name"], float(cx), float(cy), float(half[0]), float(half[1]))
        # Trench leg columns (shared with _build_trenches so the two cannot drift).
        for t in raw.get("trenches", []):
            for name, lx, ly, lhx, lhy in trench_legs(t):
                _add_center_half(name, lx, ly, lhx, lhy)
        return out

    def _validate_start_poses(self) -> None:
        """M5: validate every robot's configured start pose BEFORE the physics settle.

        Raises ``ConfigError`` (naming the robot, its pose, and the offending element) if a
        robot's bumper box overlaps field collision geometry (a solid obstacle) or another
        robot's bumper box. Cheap axis-aligned test: the bumper box's rotated-world AABB vs
        the obstacle/other-robot AABBs — a conservative superset that reliably catches the
        typo class (a pose dropped inside a wall / hub / trench leg / on top of another
        robot) without pretending to be a perfect collision query. A small penetration
        tolerance (``_SPAWN_PENETRATION_TOL``) means a mere edge-graze is allowed — only a
        pose that sinks meaningfully into an element is a typo — so borderline legal spawns
        hugging an obstacle are not falsely rejected.

        The intake collider is checked against field geometry alongside the bumper. It is
        collision geometry that reaches 0.636 m from the robot centre against the bumper's
        0.457 m, so a pose clearing the bumper by 0.1 m can still bury the deployed roller
        in a wall or trench leg — which validation passed and the reset settle then fixed by
        shoving the robot ~0.3 m off its authored pose."""
        # Bumper AABBs from the home qpos (reflects each robot's start pose), and the
        # matching intake-collider AABBs. geom_xpos is not usable here: validation runs
        # before the first mj_forward, so the collider pose is rebuilt from the wrist's
        # reset angle (u_bottom, the deployed extreme) instead.
        boxes: list[tuple[float, float, float, float]] = []
        intakes: list[tuple[float, float, float, float]] = []
        ipos, iquat = intake_collider_pose(self._wrist_p.u_bottom, self._box_hz)
        imat = np.zeros(9)
        mujoco.mju_quat2Mat(imat, np.asarray(iquat, dtype=np.float64))
        iaxis = imat.reshape(3, 3)[:2, 2] * INTAKE_HALF_LEN
        for i in range(self._n):
            qa = self._qpos_adr[i]
            rx, ry = float(self._home_qpos[qa]), float(self._home_qpos[qa + 1])
            yaw = _quat_to_yaw(self._home_qpos[qa + 3 : qa + 7])
            c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
            ax = self._bumper_hx * c + self._bumper_hy * s
            ay = self._bumper_hx * s + self._bumper_hy * c
            boxes.append((rx - ax, ry - ay, rx + ax, ry + ay))
            # Capsule endpoints yawed into the world; its plan projection is exactly that
            # segment's AABB grown by the capsule radius.
            rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            mid = rot @ np.asarray(ipos[:2]) + (rx, ry)
            half = rot @ iaxis
            lo = np.minimum(mid - half, mid + half) - INTAKE_RADIUS
            hi = np.maximum(mid - half, mid + half) + INTAKE_RADIUS
            intakes.append((float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])))

        tol = _SPAWN_PENETRATION_TOL

        def _overlap(a, b) -> bool:
            # Overlap depth on each axis; require a meaningful (> tol) penetration on BOTH so
            # an edge-graze does not count as a spawn-inside typo.
            ox = min(a[2], b[2]) - max(a[0], b[0])
            oy = min(a[3], b[3]) - max(a[1], b[1])
            return ox > tol and oy > tol

        pose_str = [
            f"({self._home_qpos[self._qpos_adr[i]]:.3f}, "
            f"{self._home_qpos[self._qpos_adr[i] + 1]:.3f}, "
            f"{_quat_to_yaw(self._home_qpos[self._qpos_adr[i] + 3 : self._qpos_adr[i] + 7]):.3f})"
            for i in range(self._n)
        ]
        # vs field collision geometry.
        for i in range(self._n):
            for name, *obb in self._spawn_obstacles:
                for part, aabb in (("", boxes[i]), (" deployed intake", intakes[i])):
                    if _overlap(aabb, tuple(obb)):
                        raise ConfigError(
                            f"robot {self._config.robots[i].name!r} start pose "
                            f"{pose_str[i]}{part} overlaps field collision geometry "
                            f"{name!r}; move the start_pose clear of that element"
                        )
        # vs another robot's spawn box.
        for i in range(self._n):
            for j in range(i + 1, self._n):
                if _overlap(boxes[i], boxes[j]):
                    raise ConfigError(
                        f"robot {self._config.robots[i].name!r} start pose {pose_str[i]} "
                        f"overlaps robot {self._config.robots[j].name!r} start pose "
                        f"{pose_str[j]}; separate their start_pose values"
                    )
        # Alliance-zone advisory (WARNING, not error): a robot spawning entirely outside
        # its own ALLIANCE ZONE is legal to simulate but almost always a config mistake —
        # its shots are G407-refused until it drives home, which read as "shooting is
        # broken" in the first real session. Partial overlap counts as inside (that is
        # the manual's own G407 bar).
        zones = fouls.alliance_zones(self._field, self._old)
        for i in range(self._n):
            x_min, y_min, x_max, y_max = zone = tuple(zones[self._sides[i]].round(4).tolist())
            bx0, by0, bx1, by1 = boxes[i]
            outside = bx1 < x_min or bx0 > x_max or by1 < y_min or by0 > y_max
            if outside:
                warnings.warn(
                    f"robot {self._config.robots[i].name!r} start pose {pose_str[i]} is "
                    f"outside its own {self._robot_alliance_name[i]} ALLIANCE ZONE "
                    f"{zone}; it cannot take a legal shot (G407) until it drives back — "
                    "is the start_pose on the right side of the field?",
                    stacklevel=2,
                )

    def _joint_qadr(self, joint_name: str) -> int:
        """qpos address of a named 1-DOF joint, or -1 if the model has no such joint
        (primitive-visual path has no rig joints)."""
        jid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if jid < 0:
            return -1
        return int(self._model.jnt_qposadr[jid])

    def _update_visual_joints(self) -> None:
        """Kinematic articulation of the visual rig joints (build step 5, DESIGN §3.4).

        Position-set (no dynamics) each control tick from core mechanism state:
          * the turret group takes the SIMULATED turret azimuth (core/shooter.py) — a
            rate-limited slew toward the own-hub bearing, not a teleport to it, so the rig
            shows the tracking lag and the wind-up of a chassis that out-spins it. The
            turret rig axis maps to world -Z (glb_inventory.md), so a + robot-frame azimuth
            needs a sign flip.
          * intake wrist mirrors intake deployed/stowed (hopper-holding OR actively
            intaking -> deployed).

        Called AFTER the physics substeps so the joints reflect the just-updated pose.
        Only runs when the model carries visual meshes; a no-op otherwise. This keeps
        core display-free: it derives targets from core state and writes qpos — no GL."""
        if not self._has_visual:
            return
        from pwrdrive.core.model import wrist_qpos

        turret = self._shooting.shooter.turret
        for i in range(self._n):
            tq = self._turret_qadr[i]
            if tq >= 0:
                # Rig axis maps to world -Z, so the joint runs backwards: hood azimuth is
                # robot_yaw - q, hence q = -turret. There is NO MESH_YAW term. The turret
                # body is nested INSIDE robot{i}_meshroot, which already carries the +90 deg
                # quat, so the joint frame is rotated with the mesh and its zero already
                # points at robot +X. Compensating again aimed the hood 90 deg clockwise of
                # wherever the logical turret said it was pointing, at every pose.
                ang = (-float(turret[i]) + np.pi) % (2 * np.pi) - np.pi
                self._data.qpos[tq] = float(np.clip(ang, -3.14, 3.14))
            wq = self._wrist_qadr[i]
            if wq >= 0:
                # The rig joint IS the encoder: q = -2*pi*u. No display-only pose left.
                self._data.qpos[wq] = wrist_qpos(float(self._wrist.u[i]))
        mujoco.mj_forward(self._model, self._data)

    def _yaw_rates(self) -> np.ndarray:
        """(N,) chassis yaw rate from qvel — the turret's disturbance input."""
        return np.array(
            [self._data.qvel[self._qvel_adr[i] + 5] for i in range(self._n)], dtype=float
        )

    def _robot_pose4(self) -> np.ndarray:
        """(N, 4) x, y, z, yaw straight from qpos (used by the intake geometry)."""
        out = np.zeros((self._n, 4))
        for i in range(self._n):
            qa = self._qpos_adr[i]
            out[i, 0:3] = self._data.qpos[qa : qa + 3]
            out[i, 3] = _quat_to_yaw(self._data.qpos[qa + 3 : qa + 7])
        return out

    def _robot_planar_vel(self) -> np.ndarray:
        """(N, 2) world-frame vx, vy from qvel (the intake's speed dependence needs it)."""
        out = np.zeros((self._n, 2))
        for i in range(self._n):
            va = self._qvel_adr[i]
            out[i] = self._data.qvel[va : va + 2]
        return out

    def _robot_twist(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """((N,3) linear velocity, (N,3) angular velocity, (N,3) body origin), world frame.

        The impact grader needs all three: the z because a BUMP landing is a horizontal
        normal where a planar closing speed is zero by construction, and the angular part
        because the intake sits 0.64 m ahead of the body, where pitching over a crest whips
        its tip down at more than a metre per second the body centre never sees. MuJoCo has
        the angular part in the body's frame, and ``match.rules = "old"`` leaves it there."""
        vel = np.zeros((self._n, 3))
        omega = np.zeros((self._n, 3))
        pos = np.zeros((self._n, 3))
        for i in range(self._n):
            va = self._qvel_adr[i]
            vel[i] = self._data.qvel[va : va + 3]
            omega[i] = self._data.qvel[va + 3 : va + 6]
            if not self._old:
                qa = self._qpos_adr[i]
                mujoco.mju_rotVecQuat(omega[i], omega[i].copy(), self._data.qpos[qa + 3 : qa + 7])
            pos[i] = self._data.xpos[self._body_ids[i]]
        return vel, omega, pos

    def _point_vel(self, robot: int, point: np.ndarray) -> np.ndarray:
        """Pre-tick world velocity of the material point of ``robot`` now at ``point``."""
        return self._pre_vel3[robot] + np.cross(self._pre_omega3[robot], point - self._pre_xpos[robot])

    def state(self) -> State:
        """Current state without advancing."""
        n = self._n
        pose = np.zeros((n, 3))
        z = np.zeros(n)
        quat = np.zeros((n, 4))
        vel = np.zeros((n, 6))
        for i in range(n):
            qa = self._qpos_adr[i]
            va = self._qvel_adr[i]
            px, py, pz = self._data.qpos[qa : qa + 3]
            q = self._data.qpos[qa + 3 : qa + 7]
            pose[i, 0] = px
            pose[i, 1] = py
            pose[i, 2] = _quat_to_yaw(q)
            z[i] = pz
            quat[i] = q
            vel[i] = self._data.qvel[va : va + 6]
        shooter = self._shooting.shooter
        return State(
            schema=STATE_SCHEMA_V7,
            tick=self._tick,
            sim_time=self._tick * self._substeps * self._dt,
            match=self._build_match_block(),
            robot_pose=pose,
            robot_z=z,
            robot_quat=quat,
            robot_vel=vel,
            robot_last_controls=self._last_controls.copy(),
            robot_hopper=self._fuel.hopper_counts(),
            robot_intake_impacts=self._intake_impacts.copy(),
            robot_intake_down=self._wrist_down.copy(),
            robot_intake_damage=self._intake_damage.astype(np.float32),
            robot_intake_destroyed=self._intake_destroyed.copy(),
            robot_flywheel_rpm=shooter.rpm.copy(),
            robot_flywheel_sp=shooter.setpoint.copy(),
            robot_spun_up=shooter.spun_up(),
            robot_turret=shooter.turret.copy(),
            robot_turret_err=shooter.turret_error(),
            robot_path_jammed=self._intake.jammed_counts(),
            robot_shot_exit=self._intake.shot_exits().copy(),
            robot_feed_dry=self._intake.feed_dry_ticks().copy(),
            fuel_pos=self._fuel.positions(self._data).astype(np.float32),
            fuel_vel=self._fuel.velocities(self._data).astype(np.float32),
            fuel_state=self._fuel.state.copy(),
            fuel_owner=self._fuel.owner.copy(),
        )

    def _build_match_block(self) -> MatchStateBlock:
        """Snapshot the FSM + ScoreState into the fixed-width MATCH block (STATE_SCHEMA_V3).
        Per-alliance arrays are ordered [RED, BLUE] (``_ALLIANCE_ORDER``)."""
        fsm = self._fsm
        # PRE_MATCH / no FSM: an all-idle block (still fixed-width for the recording).
        if fsm is None or fsm.tick < 0:
            zeros2 = np.zeros(2, dtype=np.int32)
            return MatchStateBlock(
                running=False,
                match_state=_MATCH_STATE_CODE[MatchState.PRE_MATCH],
                period=-1,
                shift=0,
                clock=FULL_MATCH_DURATION,
                elapsed=0.0,
                game_data_latched=False,
                game_data=-1,
                hub_status=np.full(2, _HUB_STATUS_CODE[HubStatus.HUB_NONE], dtype=np.int8),
                hub_active=np.ones(2, dtype=bool),
                hub_deactivated_at=np.full(2, -1.0, dtype=np.float32),
                match_points=zeros2.copy(),
                auto_fuel=zeros2.copy(),
                teleop_fuel=zeros2.copy(),
                tower_points=zeros2.copy(),
                foul_points=zeros2.copy(),
                rp_total=zeros2.copy(),
                rp_flags=np.zeros((2, 5), dtype=bool),
            )

        period = fsm.period
        hub_status = np.zeros(2, dtype=np.int8)
        hub_active = np.zeros(2, dtype=bool)
        hub_deact = np.full(2, -1.0, dtype=np.float32)
        match_points = np.zeros(2, dtype=np.int32)
        auto_fuel = np.zeros(2, dtype=np.int32)
        teleop_fuel = np.zeros(2, dtype=np.int32)
        tower_points = np.zeros(2, dtype=np.int32)
        foul_points = np.zeros(2, dtype=np.int32)
        rp_total = np.zeros(2, dtype=np.int32)
        rp_flags = np.zeros((2, 5), dtype=bool)
        for idx, alliance in enumerate(_ALLIANCE_ORDER):
            hub_status[idx] = _HUB_STATUS_CODE[fsm.hub_status(alliance)]
            hub_active[idx] = fsm.hub_active(alliance)
            deact = fsm._deactivated_at[alliance]  # noqa: SLF001 (sim owns the FSM)
            hub_deact[idx] = -1.0 if deact is None else float(deact)
            s = fsm.score.scores[alliance]
            match_points[idx] = s.match_points
            auto_fuel[idx] = s.auto_fuel
            teleop_fuel[idx] = s.teleop_fuel
            tower_points[idx] = s.tower_points
            foul_points[idx] = s.foul_points
            rp = fsm.score.ranking_points(alliance)
            rp_total[idx] = rp.total
            rp_flags[idx] = (rp.energized, rp.supercharged, rp.traversal, rp.win, rp.tie)

        game_data = -1
        if fsm.game_data == "R":
            game_data = 0
        elif fsm.game_data == "B":
            game_data = 1

        elapsed = fsm.t
        return MatchStateBlock(
            running=self._match_running,
            match_state=_MATCH_STATE_CODE[fsm.state],
            period=_PERIOD_CODE[period] if period is not None else -1,
            shift=_PERIOD_SHIFT.get(period, 0) if period is not None else 0,
            clock=max(FULL_MATCH_DURATION - elapsed, 0.0),
            elapsed=elapsed,
            game_data_latched=fsm.game_data_latched,
            game_data=game_data,
            hub_status=hub_status,
            hub_active=hub_active,
            hub_deactivated_at=hub_deact,
            match_points=match_points,
            auto_fuel=auto_fuel,
            teleop_fuel=teleop_fuel,
            tower_points=tower_points,
            foul_points=foul_points,
            rp_total=rp_total,
            rp_flags=rp_flags,
        )
