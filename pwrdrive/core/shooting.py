"""Shooting: the ball leaves the muzzle and flies. Ported from ContinuousShooter.java.

There is NO shoot button and NO hopper. A ball intaked flows through the robot's path
("intestine", intake.py) and leaves out the turret when it reaches the end. The
IntakeSystem produces per-tick ``FireRequest``s; this system decides whether the INDEXER
feeds and, if it does, launches the ball.

What stops a ball leaving (and nothing else does)
-------------------------------------------------
ContinuousShooter.java:115-123, verbatim in behaviour::

    if (turretSubsystem.getAimTimeLeftMs() > TurretConstants.kTurretOffByMs
        || !shooterSubsystem.isShooterSpunUp()) { isShooting = false; indexSubsystem.stopMotor(); }
    isShooting = true; indexSubsystem.runMotor();

Two gates, both about the MECHANISM: the turret is within 20 ms of its goal, and both
flywheels are inside the 1 rps band. That is the whole interlock. The real robot has no
position check, no line-of-sight check and no range check — if the indexer feeds, the ball
goes, wherever the robot happens to be standing. So does this one.

Where the ball goes
-------------------
It is a projectile, not a schedule. It leaves the MUZZLE (the turret pivot plus the hood
radius, ``shooting.turret_offset`` + ``shooting.muzzle_radius``), in the direction the
turret is ACTUALLY pointing (chassis yaw + ``ShooterSystem.turret``, which is a slew with
lag, not a teleport onto the bearing), at ``ballistics.LAUNCH_ELEVATION``, at a speed that
comes from the live flywheel state (``ballistics.muzzle_speed``),
plus the chassis' own velocity — the ball carries the robot's motion, which is why the aim
leads for it (``aiming.shot``).

From there it is integrated as a no-drag arc, contact-free and gravity-compensated exactly
as a carried ball is (fuel.py parking), so it is a VISIBLE OBJECT the whole way and costs
the solver nothing. It ends one of two ways:

  * it falls through the HUB's top opening (41.7 in across at 72 in up, manual p22/p46) —
    the ball is taken by the hub, ``MatchFSM.register_fuel_arrival`` assesses it, and it
    recirculates out one of the 4 base exits after ``recirculation.processing_delay``;
  * or it doesn't, and it is handed back to the physics engine at ``shooting.handoff_z``
    with its real velocity, so it lands, bounces and rolls where it was going to anyway.
    A missed shot is a ball on the carpet that someone has to go and collect.

There is no accuracy roll. A shot misses because of where it was pointed, how fast the
wheels were actually turning and how fast the chassis was moving — all of which are
recoverable from the ball's own trajectory (``ShotEvent`` "MISSED" carries the miss offset
in the opening plane).

G407 is a SCORING rule, not an interlock
-----------------------------------------
Manual p65: a robot may not launch into its HUB unless its BUMPERS are partially or fully
within its own ALLIANCE ZONE. That is a rule the referees enforce, not something the robot
refuses to do — the real robot shoots from wherever it is. So an out-of-zone launch still
flies and still lands; it just is not scoring-eligible, and if it goes into the HUB it is a
MAJOR foul (``core.fouls``). A pass, which does not, is free. ``match.rules = "old"``: a foul for
any launch from outside under ``shooting.policy == miss_eject``, and none otherwise. Only the
robot named in ``shooting.legal_robot`` holds a ball back that would break it, see ``_strays``.

Determinism (DESIGN §3.1): all randomness draws from an injected ``numpy.Generator`` child
stream in a documented call order (see ``ShootingSystem.tick``), and the scatter of the shots from
one of its own. Flight is analytic, so a
launch is a pure function of the state it left from.

Purity: mujoco + numpy + config + core only. No renderer, no GL.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, replace

import mujoco
import numpy as np

from pwrdrive.config.models import Alliance as ConfigAlliance
from pwrdrive.config.models import Config, MatchRules, ShotPolicy
from pwrdrive.core import aiming, ballistics, fouls, strikes
from pwrdrive.core.fuel import FuelState, FuelSystem
from pwrdrive.core.match import TICK_DT, MatchFSM
from pwrdrive.core.model import FieldData
from pwrdrive.core.passing import INSIDE, MUZZLE, PASS_LONG, PASS_SHORT, Passes
from pwrdrive.core.scoring import Alliance, FoulLevel
from pwrdrive.core.shooter import BY_BALL, READIED, SPREAD, STOWED, ShooterSystem, wrap_pi

# Config-alliance ("blue"/"red") -> scoring Alliance enum ("B"/"R").
_ALLIANCE_MAP = {ConfigAlliance.BLUE: Alliance.BLUE, ConfigAlliance.RED: Alliance.RED}


class ShotResult(enum.Enum):
    """Outcome of a fire request this tick (for the event stream + tests)."""

    NONE = "NONE"  # nothing to fire: fire-rate cooldown, or shooting disabled in config.
    FIRED = "FIRED"  # the indexer fed and the ball left the muzzle.
    HELD = "HELD"  # the indexer did NOT feed (ContinuousShooter's two gates, or manual_fire).


LID_REACH = 0.05  # m above a ball that rests on the opening, more than it falls in a tick
NOBODY = -1  # the robot of a ball that fell into a hub without being shot
CROSSING_S = 0.1  # s of driving out of our zone that a launch at the hub leaves room for
AT_HUB_M = 1.0  # m from the middle of the hub: a point aimed at this near is a shot at the hub


@dataclass(frozen=True)
class ShotEvent:
    """One shooting event (arrival/recirc are separate scheduled events).

    ``kind`` is a ShotResult for shoot attempts, or ``"ARRIVAL"`` / ``"MISSED"`` /
    ``"RECIRC"`` / ``"FOUL_G407"`` for what happens to the ball afterwards. ``data`` carries
    a small immutable tuple for the recording stream: ``FIRED`` -> ``(ball, arrival_tick,
    accurate)``, ``ARRIVAL`` -> ``(ball, alliance, scored, accurate)``, ``MISSED`` ->
    ``(ball, short_m, left_m)`` (where the ball crossed the opening plane, relative to the
    opening centre, in metres along and across the shot line), ``HELD`` -> ``(reason,)``,
    ``PASSED`` -> ``(ball, x, y)`` (where a ball not meant for the hub came down)."""

    tick: int
    robot: int
    kind: str
    data: tuple = ()


@dataclass(frozen=True)
class Aiming:
    """What `ShootingConfig.legal_robot` can do from where it is."""

    home: bool = False  # in its zone: it launches at the hub, elsewhere it passes
    blocked: str = ""  # why no pass can be made from here: "roof", "line", "hub", "close" or "far"
    held: str = ""  # why the ball at the muzzle did not leave this tick
    flight: float = 0.0  # s from the muzzle to the target


@dataclass
class _Flight:
    """A launched ball: the arc it is on, and what happens when the arc ends.

    ``p0``/``v0`` are the world-frame release pose and velocity; everything else about the
    trajectory follows from them and ``launch_tick`` analytically, so a flight is a pure
    function of the mechanism state it left from and nothing accumulates.

    ``arrival_tick`` is the SIM tick the ball falls through the hub opening, set only when
    the trajectory actually does; a shot that misses has ``arrival_tick = None`` and ends by
    being handed back to the physics engine. ``score`` records scoring eligibility at
    release — the match was running (B2) AND the bumpers were in the alliance zone (G407).
    ``match_start_tick`` is captured at fire time so the arrival's ENABLED time can be
    recovered when it resolves: the FSM assesses on enabled time, not sim time."""

    ball: int
    robot: int
    alliance: Alliance
    alliance_name: str  # "blue"/"red" for the hub-exit geometry.
    p0: np.ndarray
    v0: np.ndarray
    launch_tick: int
    score: bool
    match_start_tick: int  # sim tick AUTO began (for enabled-time arrival); -1 if not running.
    arrival_tick: int | None = None  # None: this shot does not go in.
    miss_off: np.ndarray | None = None  # (2,) opening-plane offset for a shot that missed.
    scored: bool | None = None  # set at arrival (always False for a non-scoring flight).
    recirc_tick: int | None = None  # set at arrival.
    strike_t: float = -1.0  # s after launch at which it meets the field; -1 if it does not.
    done: bool = False  # handed back to physics (a miss) — no longer on the arc.
    at_hub: bool = True  # False: the turret was aimed at a field point, so this is a pass.


class ShootingSystem:
    """Per-Sim shooting + flight scheduler over the FuelSystem and MatchFSM.

    Called once per control tick, AFTER ``MatchFSM.update`` and BEFORE controls are
    applied to the drivetrain (so shot legality reads the pose the shot is taken from).
    Owns no clock: the Sim passes the current control ``tick``.
    """

    def __init__(self, config: Config, fuel: FuelSystem, field: FieldData):
        self._config = config
        self._sc = config.shooting
        self._old_rules = config.match.rules is MatchRules.OLD
        zones = fouls.alliance_zones(field, self._old_rules)
        self._zone = {"red": zones[fouls.RED], "blue": zones[fouls.BLUE]}
        self._referee: tuple[fouls.Book, fouls.Rules] | None = None
        self.last_launch: dict[int, tuple[int, int, bool]] = {}  # ball -> tick, robot, at its hub
        self._rc = config.recirculation
        self._fuel = fuel
        self._field = field
        self._n = config.num_robots
        self._radius = config.fuel.diameter / 2.0
        self.shooter = ShooterSystem(config.shooter, self._n, TICK_DT, config.our_shooter)
        self.scatter = np.zeros(self._n)  # spread of each robot's shots, in units of SPREAD
        self.scatter_rng = np.random.default_rng(0)
        self.believed = np.zeros((self._n, 3))  # x, y, yaw: the pose it aims by less the true one
        self.readied = np.full(self._n, BY_BALL)
        self.gauged = np.zeros(self._n, bool)  # whether it aims by `gauge`, not by the true values
        self.gauge = np.zeros((self._n, 4))  # its height, vx, vy and yaw rate

        # Per-robot alliance (scoring enum) + name string, resolved once.
        self._alliance: list[Alliance] = []
        self._alliance_name: list[str] = []
        for entry in config.robots:
            self._alliance.append(_ALLIANCE_MAP[entry.alliance])
            self._alliance_name.append(str(entry.alliance.value))

        # Fire-rate cooldown in ticks (>=1 so a held button can't fire every tick beyond
        # the rate). ceil(rate * dt) inverse: min ticks between shots.
        rate = max(self._sc.fire_rate, 1e-9)
        self._cooldown_ticks = max(1, int(round(1.0 / (rate * TICK_DT))))

        self._hub_exits = {
            name: field.hub_exits(name, self._radius, self._rc.exit_inset)
            for name in ("blue", "red")
        }
        self._flat = field.opening_flats
        self._parts = strikes.NONE
        # (cx, cy, hx, hy, top) for every solid field box a falling ball can bounce off.
        self._solid_boxes: list[tuple[float, float, float, float, float]] = []
        for key in () if self._flat else ("hubs", "towers", "outposts"):
            for e in field.raw.get(key, []):
                cx, cy = e["center"]
                hx, hy, hz = e["half"]
                self._solid_boxes.append((float(cx), float(cy), float(hx), float(hy), 2.0 * hz))

        self.trusted = False  # `legal_robot` chooses its passes itself: only hub shots are watched
        self._model: mujoco.MjModel | None = None
        self._roofs: list[tuple[float, float, float, float]] = []
        self._legal = self._sc.legal_robot
        self._passes: Passes | None = None
        if self._legal is not None:
            name = self._alliance_name[self._legal]
            hubs = np.array([(*np.subtract(h["center"], h["half"][:2]),
                              *np.add(h["center"], h["half"][:2]))
                             for h in map(field.hub, ("blue", "red"))])  # fmt: skip
            self._passes = Passes((field.length, field.width), field.alliance_zone(name),
                                  name == "red", hubs)  # fmt: skip

        self.reset()

    def bind_model(self, model: mujoco.MjModel, robot_body_ids: list[int]) -> None:
        """Give the shooter the compiled model, whose boxes a ball in the air can strike."""
        self._model = model
        if self._flat:
            self._parts = strikes.parts(model, self._sc.handoff_z - self._radius)
        self._roofs = [
            (*(model.geom_pos[g, :2] - model.geom_size[g, :2]),
             *(model.geom_pos[g, :2] + model.geom_size[g, :2]))
            for g in range(model.ngeom) if model.geom(g).name.endswith("_ceiling")
        ]  # fmt: skip

    def warm_up(self) -> None:
        """Compile what the first shot needs, which would otherwise hold up the match."""
        if self._flat:
            strikes.in_hexagon(0.0, 0.0, self._flat)
            self._strike_time(np.zeros(3), np.zeros(3), -1)

    def _strike_time(self, p0: np.ndarray, v0: np.ndarray, lid: int) -> float:
        return strikes.arc_strike(
            self._parts, *p0, *v0, self._radius, lid, TICK_DT, self._sc.handoff_z
        )

    def bind_referee(self, book: fouls.Book, rules: fouls.Rules) -> None:
        self._referee = book, rules

    def reset(self) -> None:
        self._cooldown = np.zeros(self._n, dtype=np.int32)
        self.last_launch.clear()
        self._flights: list[_Flight] = []
        self._loose: dict[int, _Flight] = {}
        self._pending_foul: tuple[int, str] | None = None
        self._yaw_rate = np.zeros(self._n)
        self._aim = np.full((self._n, 2), np.nan)
        self.aiming, self.trusted = Aiming(), False
        self.believed[:], self.readied[:], self.gauged[:] = 0.0, BY_BALL, False
        self.shooter.reset()

    def arm(self, pose4: np.ndarray, path_counts: np.ndarray) -> None:
        """Bring the shooter to its steady state for the settled reset pose (see
        ``ShooterSystem.snap_to``). Called at the END of ``Sim.reset``, after the settle,
        so the wheels and the turret start from the pose the episode actually begins at."""
        if not self._config.shooter.start_ready:
            self.shooter.spin_down()
            return
        self.shooter.snap_to(*self._aim_inputs(pose4, path_counts, None))

    def target(self, robot: int) -> tuple[float, float, float]:
        """What the turret is aimed at: the point in ``Controls.aim`` if there is one, on the
        floor, or the middle of the own hub's opening."""
        hub = self._field.hub_opening_center(self._alliance_name[robot], self._sc.hub_opening_z)
        x, y = self._aim[robot]
        if np.isnan(x) or np.hypot(x - hub[0], y - hub[1]) < AT_HUB_M:
            return hub
        return float(x), float(y), self._radius

    def _aim_inputs(self, pose4: np.ndarray, path_counts, vel: np.ndarray | None):
        """(range for the wheels, robot-frame azimuth for the turret, armed) of every robot, from
        ``aiming.shot``. ``vel`` is (N,3) field-frame vx, vy, yaw rate; None (reset) is at rest."""
        vel = np.zeros((self._n, 3)) if vel is None else np.array(vel, float)
        pose4 = pose4 + self.believed[:, [0, 1, 1, 2]] * (1.0, 1.0, 0.0, 1.0)
        pose4[self.gauged, 2] = self.gauge[self.gauged, 0]
        vel[self.gauged] = self.gauge[self.gauged, 1:]
        shots = [
            aiming.shot(
                self._config, pose4[i], vel[i], self.target(i), robot=i, flats=self._flat
            )
            for i in range(self._n)
        ]
        self._azimuth = np.array([s.azimuth for s in shots])
        self._shots = shots
        loaded = np.asarray(path_counts, dtype=np.int64) > 0
        armed = np.where(self.readied == BY_BALL, loaded, self.readied == READIED)
        return np.array([s.distance for s in shots]), np.array([s.turret for s in shots]), armed

    # -- geometry helpers --------------------------------------------------------------

    def _turret_point(self, pose4: np.ndarray, robot: int) -> np.ndarray:
        """World-frame turret PIVOT for `robot` from its (x,y,z,yaw) pose (CAD: the
        turret rig group's attachment origin, ``turret_offset``)."""
        rx, ry, rz, yaw = pose4[robot]
        ox, oy, oz = self._config.launch(robot).turret_offset
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([rx + c * ox - s * oy, ry + s * ox + c * oy, rz + oz])

    def muzzle(self, pose4: np.ndarray, robot: int) -> tuple[np.ndarray, float]:
        """(world muzzle point, world launch azimuth) for `robot` RIGHT NOW.

        The azimuth is the chassis yaw plus the turret's ACTUAL angle — the slewed one from
        ``ShooterSystem.turret``, lag and all, not the bearing it is chasing. The muzzle sits
        a hood radius out along that azimuth from the pivot, so it moves with the turret and
        a ball leaves from where the hood is pointing."""
        yaw = float(pose4[robot, 3])
        azimuth = wrap_pi(yaw + float(self.shooter.turret[robot]))
        pivot = self._turret_point(pose4, robot)
        r = self._config.launch(robot).muzzle_radius
        return pivot + np.array([r * np.cos(azimuth), r * np.sin(azimuth), 0.0]), azimuth

    def _bumper_in_alliance_zone(self, pose4: np.ndarray, robot: int) -> bool:
        """G407: is the robot's bumper box at least partially inside its ALLIANCE ZONE?

        The bumper box is axis-aligned only when yaw is a multiple of 90 deg; for a general
        yaw we test the box's world-space AABB overlap with the (axis-aligned) alliance-zone
        rectangle. AABB overlap is a conservative superset of the true rotated-box overlap
        (it can only report *inside* when the rotated box is also at least partially inside,
        for an axis-aligned target rectangle it is exact at the extremes) -- and "partially
        within" is the manual's own bar, so a slightly generous partial test is faithful."""
        rp = self._config.robot_params
        rx, ry, _, yaw = pose4[robot]
        hx = rp.bumper_length / 2.0
        hy = rp.bumper_width / 2.0
        c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
        # Half-extents of the rotated box's world AABB.
        ax = hx * c + hy * s
        ay = hx * s + hy * c
        x_min, y_min, x_max, y_max = self._zone[self._alliance_name[robot]]
        return rx + ax >= x_min and rx - ax <= x_max and ry + ay >= y_min and ry - ay <= y_max

    def _home(self, pose4: np.ndarray, vel: np.ndarray | None) -> bool:
        """Whether a ball `legal_robot` lets go now may go into its hub, with room to spare."""
        i, p = self._legal, self._passes
        rp, (x, _, _, yaw) = self._config.robot_params, pose4[i]
        reach = 0.5 * (rp.bumper_length * abs(np.cos(yaw)) + rp.bumper_width * abs(np.sin(yaw)))
        leaving = 0.0 if vel is None else max(float(vel[i, 0]) * (-1.0 if p.red else 1.0), 0.0)
        return bool(p.depth(x) - reach + INSIDE + CROSSING_S * leaving < p.line)

    def _aim_legally(self, pose4: np.ndarray, vel: np.ndarray | None) -> None:
        """Outside its zone `legal_robot` aims a pass, unless it was given a point to aim at."""
        i, p = self._legal, self._passes
        if self.trusted:
            self.aiming = Aiming(self._home(pose4, vel))
            return
        x, y = (float(v) for v in pose4[i, :2])
        home, to, blocked = self._home(pose4, vel), p.landing(x, y), ""
        if np.isnan(self._aim[i, 0]) and not home:
            self._aim[i] = to or p.next_landing(x, y)
        if not home:
            if any(x0 - MUZZLE < x < x1 + MUZZLE and y0 < y < y1 for x0, y0, x1, y1 in self._roofs):
                blocked = "roof"
            elif to is None:
                blocked = "line" if p.depth(x) < p.outside + INSIDE else "hub"
        self.aiming = Aiming(home, blocked)

    def _at_hub(self, robot: int, hub) -> bool:
        aim = self._aim[robot]
        return bool(np.isnan(aim[0]) or np.hypot(*(aim - hub[:2])) < AT_HUB_M)

    def _goes_in(self, p0: np.ndarray, v0: np.ndarray, hub):
        """`ballistics.opening_pass`, with the opening's real shape where the field has it."""
        passes, t, off = ballistics.opening_pass(
            p0, v0, (hub[0], hub[1]), float(hub[2]), self._sc.opening_radius
        )
        if self._flat:
            passes = off is not None and bool(strikes.in_hexagon(off[0], off[1], self._flat))
        return passes, t, off

    def _fouls(self, robot: int, pose4: np.ndarray, p0: np.ndarray, v0: np.ndarray, hub) -> bool:
        """Whether a ball let go now is a `trusted` robot's shot at the hub from outside."""
        if robot != self._legal or not self.trusted or self._bumper_in_alliance_zone(pose4, robot):
            return False
        return self._at_hub(robot, hub) or bool(self._goes_in(p0, v0, hub)[0])

    def _strays(self, robot: int, p0: np.ndarray, v0: np.ndarray) -> bool:
        """Whether a ball let go now is neither a shot from the own zone nor a pass that comes down
        there."""
        if robot != self._legal or self.aiming.home or self.trusted:
            return False
        down = ballistics.descent_time(p0[2], v0[2], self._sc.handoff_z)
        if down is None:
            return True
        t = np.linspace(0.0, down, 40)[:, None]
        return not self._passes.pass_lands(p0[:2] + v0[:2] * t)

    def _turret_distance_to_hub(self, pose4: np.ndarray, robot: int) -> float:
        pnt = self._turret_point(pose4, robot)
        target = np.array(
            self._field.hub_opening_center(self._alliance_name[robot], self._sc.hub_opening_z)
        )
        return float(np.linalg.norm(target - pnt))

    # -- the tick driver ---------------------------------------------------------------

    def tick(
        self,
        data: mujoco.MjData,
        tick: int,
        pose4: np.ndarray,  # (N,4) x,y,z,yaw
        fire_requests: list,  # list[intake.FireRequest]: front balls ready to leave the turret
        shoot: np.ndarray,  # (N,) bool — only consulted when shooting.manual_fire is True
        fsm: MatchFSM,
        rng: np.random.Generator,
        *,
        match_running: bool = True,
        match_start_tick: int = 0,
        yaw_rate: np.ndarray | None = None,
        vel: np.ndarray | None = None,  # (N,2) world chassis velocity (lead comp + ball carry)
        aim: np.ndarray | None = None,  # (N,2) field point to aim at instead of the hub, or NaN
        seen: np.ndarray | None = None,  # (N,3) vx, vy, yaw rate as the robot measures them
        powered: bool = True,  # False: flywheels and turrets get no command and stay as they are
    ) -> list[ShotEvent]:
        """Advance shooting by one control tick. Returns the events emitted this tick.

        The IntakeSystem produces ``fire_requests`` — front balls that reached the end of the
        path. Each one leaves unless ContinuousShooter's two mechanism gates stop the
        indexer (turret within 20 ms of goal, both wheels spun up). With
        ``shooting.manual_fire=True`` a ready ball also waits on ``shoot[robot]`` (a policy
        seam the real robot does not have). Every ball that leaves is reported back to the
        intake via ``self._on_fired`` (bound by the Sim) so the path FIFO stays consistent.

        ``tick`` is the SIM tick (free-running) used for all scheduling and recording
        alignment. Scoring is assessed on ENABLED time (B2): the FSM runs on
        ``tick - match_start_tick`` while the match is running, so a flight's arrival is
        registered at its match-relative time. ``match_running`` gates whether a *new* shot
        this tick is scoring-eligible; so does G407 (bumpers in the own alliance zone). A
        shot that is eligible for neither still flies and still lands.

        ``yaw_rate`` (N,) and ``vel`` (N,2) are the chassis twist this tick: the yaw rate is
        recorded state, the linear velocity is carried by the ball at release. The aim leads by
        ``seen``, what the robot's own sensors say of that twist; without it, by the twist itself.

        RNG call order (deterministic, DESIGN §3.1): flights advance and arrivals resolve
        first (no draws — flight is analytic, there is no accuracy roll); then fire requests
        are processed in the order the intake produced them (robot index order), drawing
        nothing; then recirculations due this tick each draw, in flight-order: 1 integer
        (exit pick) + 2 uniforms (speed jitter, lateral jitter).
        """
        events: list[ShotEvent] = []

        # Cooldowns tick down.
        np.maximum(self._cooldown - 1, 0, out=self._cooldown)

        # 0) Flywheel + turret advance one control tick, BEFORE any fire request is judged:
        # a shot is released from the mechanism state the tick it leaves, not the previous.
        omega = np.zeros(self._n) if yaw_rate is None else np.asarray(yaw_rate, dtype=float)
        self._yaw_rate = omega
        self._aim[:] = np.nan if aim is None else aim
        given = ~np.isnan(self._aim[:, 0])
        if self._legal is not None:
            self._aim_legally(pose4, vel)
        if seen is None:
            seen = np.column_stack((np.zeros((self._n, 2)) if vel is None else vel, omega))
        dist, bearing, armed = self._aim_inputs(pose4, self._fuel.hopper_counts(), seen)
        if powered:
            self.shooter.update(dist, bearing, armed)
        if self._legal is not None:
            shot, now = self._shots[self._legal], self.aiming
            blocked = now.blocked
            if not (now.home or blocked or self.trusted):
                if shot.why == aiming.TOO_FAR and shot.miss > PASS_SHORT:
                    blocked = "far"
                elif shot.why == aiming.TOO_CLOSE and shot.miss > PASS_LONG:
                    blocked = "close"
            self.aiming = replace(now, blocked=blocked, flight=shot.flight)

        # 1) Move every ball in the air along its arc; resolve the ones whose arc ended.
        events.extend(self._advance_flights(data, tick, fsm))
        if self._flat:
            events.extend(self._take_loose_balls(data, tick, fsm, match_running, match_start_tick))

        # 2) Process fire requests, in the order the intake produced them (robot index order).
        for req in fire_requests:
            i = req.robot
            if given[i] and not bool(shoot[i]):
                continue
            if self.readied[i] == STOWED:
                continue
            # manual_fire gate: a ready ball only leaves when the trigger is asserted.
            if self._sc.manual_fire and not (i < len(shoot) and bool(shoot[i])):
                events.append(ShotEvent(tick, i, ShotResult.HELD.value, data=("manual",)))
                continue
            self._pending_foul = None
            result, result_data = self._fire_request(
                data, tick, pose4, i, int(req.ball), fsm, vel, match_running, match_start_tick
            )
            if result is not ShotResult.NONE:
                events.append(ShotEvent(tick, i, result.value, data=result_data))
            if result is ShotResult.HELD and i == self._legal:
                self.aiming = replace(self.aiming, held=str(result_data[0]))
            if self._pending_foul is not None:
                robot, opp = self._pending_foul
                events.append(ShotEvent(tick, robot, "FOUL_G407", data=(opp, 15)))
                self._pending_foul = None

        # 3) Recirculate flights whose hub processing delay has elapsed.
        still: list[_Flight] = []
        for fl in self._flights:
            if fl.recirc_tick is not None and tick >= fl.recirc_tick:
                self._recirculate(data, fl, rng)
                if fl.robot != NOBODY:
                    events.append(
                        ShotEvent(tick, fl.robot, "RECIRC", data=(fl.ball, fl.alliance.value))
                    )
            elif not fl.done:
                still.append(fl)
        self._flights = still

        return events

    # -- flight ---------------------------------------------------------------------------

    def _advance_flights(
        self, data: mujoco.MjData, tick: int, fsm: MatchFSM
    ) -> list[ShotEvent]:
        """Write every airborne ball to where it actually is, and end the arcs that ended.

        The ball keeps the contact-free, gravity-compensated treatment a parked ball gets
        (fuel.py), so it is out of broadphase and costs the solver nothing — it is simply
        somewhere real. ``qvel`` carries the true instantaneous velocity so the recorded
        fuel velocity is honest.

        Two ways an arc ends. It falls through the hub opening (``arrival_tick``): the hub
        takes the ball, the FSM assesses it, and it stows out of sight until it recirculates.
        Or it doesn't, and once it comes back down to ``handoff_z`` it is handed to the
        physics engine with its real velocity and lands, bounces and rolls like any other
        loose ball."""
        events: list[ShotEvent] = []
        moved = False
        for fl in self._flights:
            if fl.done or fl.recirc_tick is not None:
                continue
            t = (tick - fl.launch_tick) * TICK_DT

            if fl.arrival_tick is not None and tick >= fl.arrival_tick:
                events.append(self._arrive(tick, fl, fsm))
                self._fuel.stow(data, fl.ball)
                moved = True
                continue

            pos = ballistics.position_at(fl.p0, fl.v0, t)
            vel = ballistics.velocity_at(fl.v0, t)
            # A shot that is not going in can still run into the hub tower or a wall on the
            # way past. Hand it to physics at the last point OUTSIDE the structure so it
            # bounces off the face instead of sailing through it.
            if self._flat:
                struck = 0.0 <= fl.strike_t <= t
                before = fl.strike_t
            else:
                struck = fl.arrival_tick is None and self._inside_structure(pos)
                before = max(0.0, t - TICK_DT)
            if struck:
                pos = ballistics.position_at(fl.p0, fl.v0, before)
                vel = ballistics.velocity_at(fl.v0, before)
            if struck or (fl.arrival_tick is None and vel[2] < 0.0 and pos[2] <= self._sc.handoff_z):
                self._fuel.recirculate(data, fl.ball, self._clear_of_structures(pos), vel)
                fl.done = True
                self._loose[fl.ball] = fl
                if not fl.at_hub:
                    where = (fl.ball, float(pos[0]), float(pos[1]))
                    events.append(ShotEvent(tick, fl.robot, "PASSED", data=where))
                    continue
                off = fl.miss_off if fl.miss_off is not None else np.zeros(2)
                events.append(
                    ShotEvent(
                        tick, fl.robot, "MISSED", data=(fl.ball, float(off[0]), float(off[1]))
                    )
                )
                continue

            q = self._fuel.qpos_slice(fl.ball)
            data.qpos[q.start : q.start + 3] = pos
            d = self._fuel.dof_slice(fl.ball)
            data.qvel[d.start : d.start + 3] = vel
            moved = True
        if moved:
            mujoco.mj_kinematics(self._fuel.model, data)
        return events

    def _arrive(self, tick: int, fl: _Flight, fsm: MatchFSM) -> ShotEvent:
        fl.scored = False
        if fl.score:
            # Enabled (match-relative) arrival time — the FSM assesses on this, NOT
            # the free-running sim time (B2). A pre-match free-drive of any length
            # does not shift the assessment window.
            t_arrival = max(0, fl.arrival_tick - fl.match_start_tick) * TICK_DT
            fl.scored = fsm.register_fuel_arrival(fl.alliance, t_arrival)
        fl.recirc_tick = fl.arrival_tick + self._recirc_delay_ticks()
        data = (fl.ball, fl.alliance.value, bool(fl.scored), True)
        return ShotEvent(tick, fl.robot, "ARRIVAL", data=data)

    def _take_loose_balls(
        self,
        data: mujoco.MjData,
        tick: int,
        fsm: MatchFSM,
        match_running: bool,
        match_start_tick: int,
    ) -> list[ShotEvent]:
        """Balls that dropped into a hub's opening, whoever's it is. One that was a shot which
        struck something may still score."""
        events = []
        rim = self._sc.hub_opening_z
        in_play = self._fuel.state == FuelState.IN_PLAY
        for ball in [b for b in self._loose if not in_play[b]]:
            del self._loose[ball]
        height = self._fuel.positions(data)[:, 2]
        above = in_play & (height > rim) & (height < rim + self._radius + LID_REACH)
        for ball in map(int, np.flatnonzero(above)):
            x, y, _ = self._fuel.positions(data)[ball]
            for alliance in (Alliance.BLUE, Alliance.RED):
                name = "blue" if alliance is Alliance.BLUE else "red"
                cx, cy, _ = self._field.hub_opening_center(name, rim)
                if not strikes.in_hexagon(x - cx, y - cy, self._flat):
                    continue
                shot = self._loose.pop(ball, None)
                self._fuel.drop_in(data, ball)
                if shot is None:
                    shot = _Flight(
                        ball=ball,
                        robot=NOBODY,
                        alliance=alliance,
                        alliance_name=name,
                        p0=np.array([x, y, rim]),
                        v0=np.zeros(3),
                        launch_tick=tick,
                        score=False,
                        match_start_tick=-1,
                    )
                fl = _Flight(
                    ball=ball,
                    robot=shot.robot,
                    alliance=alliance,
                    alliance_name=name,
                    p0=shot.p0,
                    v0=shot.v0,
                    launch_tick=shot.launch_tick,
                    score=shot.score and match_running,
                    match_start_tick=match_start_tick if match_running else -1,
                    arrival_tick=tick,
                )
                arrival = self._arrive(tick, fl, fsm)
                if fl.robot != NOBODY:
                    events.append(arrival)
                self._flights.append(fl)
                break
        return events

    @staticmethod
    def _miss_alongside(p0: np.ndarray, opening, off) -> np.ndarray:
        """Resolve a miss in the opening plane onto the shot line: (long, left) in metres.

        World dx/dy says nothing a driver can use. "0.6 m long, 0.1 m left" says the wheels
        were fast; "0.1 m long, 0.7 m left" says the turret hadn't caught up. If the shot
        never climbed to the opening at all, ``off`` is None and both are NaN — the ball
        fell short of the height, not of the range."""
        if off is None:
            return np.array([np.nan, np.nan])
        line = np.array([opening[0] - p0[0], opening[1] - p0[1]])
        n = float(np.hypot(*line))
        if n < 1e-9:
            return np.asarray(off, dtype=float)
        u = line / n
        return np.array([float(off @ u), float(off @ np.array([-u[1], u[0]]))])

    def _inside_structure(self, pos: np.ndarray) -> bool:
        """Is this point inside a solid field box (hub / tower / outpost)?"""
        pad = self._radius
        return any(
            pos[2] < top + pad
            and abs(pos[0] - cx) < hx + pad
            and abs(pos[1] - cy) < hy + pad
            for cx, cy, hx, hy, top in self._solid_boxes
        )

    def _clear_of_structures(self, pos: np.ndarray) -> np.ndarray:
        """Nudge a hand-off point out of any solid field box it landed inside.

        A ball that hits the hub or a tower on the way down would otherwise be activated
        INSIDE that geom, which the solver resolves by squirting it out at speed. Pushing it
        to the nearest face first is what "it bounced off the structure" looks like."""
        out = np.array(pos, dtype=float)
        for box in self._solid_boxes:
            cx, cy, hx, hy, top = box
            if out[2] > top or abs(out[0] - cx) > hx or abs(out[1] - cy) > hy:
                continue
            dx, dy = out[0] - cx, out[1] - cy
            pad = self._radius + 0.02
            if hx - abs(dx) < hy - abs(dy):
                out[0] = cx + np.sign(dx or 1.0) * (hx + pad)
            else:
                out[1] = cy + np.sign(dy or 1.0) * (hy + pad)
        return out

    def bind_intake(self, on_fired) -> None:
        """Give the shooter the intake's ``on_fired(robot, ball)`` path-cleanup callback
        (bound by the Sim; direct-call tests may skip it)."""
        self._on_fired = on_fired

    def _notify_fired(self, robot: int, ball: int) -> None:
        cb = getattr(self, "_on_fired", None)
        if cb is not None:
            cb(robot, ball)

    def _fire_request(
        self,
        data: mujoco.MjData,
        tick: int,
        pose4: np.ndarray,
        robot: int,
        ball: int,
        fsm: MatchFSM,
        vel: np.ndarray | None,
        match_running: bool,
        match_start_tick: int,
    ) -> tuple[ShotResult, tuple]:
        """Feed one ready front ball, or don't. Returns ``(result, event_data)``:
          * FIRED -> ``(ball, arrival_tick, accurate)``, the ball left the muzzle;
          * HELD  -> ``(reason,)``, the indexer did not feed;
          * NONE  -> fire-rate cooldown or shooting disabled in config.

        ``"spinup"`` and ``"aim"`` are the two conditions in ContinuousShooter.java:115-123; the
        real robot has nothing that refuses a shot on position. ``shooting.legal_robot`` has: the
        reasons in ``Aiming.blocked``, and ``"stray"``, a ball that would land somewhere else.
        """
        if not self._sc.enabled:
            return ShotResult.NONE, ()
        if self._cooldown[robot] > 0:
            return ShotResult.NONE, ()
        # The ball must actually be the front of the path (defensive; the intake guarantees it).
        if not self._fuel.hoppers[robot] or self._fuel.hoppers[robot][0] != ball:
            return ShotResult.NONE, ()

        if robot == self._legal and self.aiming.blocked == "roof":
            return ShotResult.HELD, ("roof",)

        # ContinuousShooter.java:115-120 — the indexer runs only when the turret is within
        # kTurretOffByMs of its goal AND both wheels are inside kShooterVelocityTolerance.
        # A ball blocked here waits at the path end and retries next tick, exactly as the
        # real indexer stalls with the ball sitting against the stopped feed roller. The goal is
        # ahead of the aim while the robot turns, so the turret must be within reach of both.
        if self._config.shooter.enabled:
            if not bool(self.shooter.wheels_ready()[robot]):
                return ShotResult.HELD, ("spinup",)
            off = wrap_pi(self.shooter.turret[robot] - self._azimuth[robot])
            if not self.shooter.aim_ready()[robot] or abs(off) > self._config.shooter.aim_tolerance:
                return ShotResult.HELD, ("aim",)

        p0, azimuth = self.muzzle(pose4, robot)
        opening = self._field.hub_opening_center(self._alliance_name[robot], self._sc.hub_opening_z)
        speed = self.shooter.exit_speed(robot, float(opening[2]) - float(p0[2]))
        v0 = ballistics.launch_velocity(azimuth, speed)
        # The ball leaves the robot carrying the robot's own motion.
        carried = np.zeros(3) if vel is None else np.array([*vel[robot, :2], 0.0])
        going = v0 + carried
        if self._strays(robot, p0, going) or self._fouls(robot, pose4, p0, going, opening):
            return ShotResult.HELD, (self.aiming.blocked or "stray",)
        if self.scatter[robot] > 0.0:
            v0 = ballistics.launch_velocity(*self._scattered(robot, azimuth, speed))
        v0 = v0 + carried
        self._cooldown[robot] = self._cooldown_ticks
        self.shooter.on_shot(robot)

        passes, t_open, off = self._goes_in(p0, v0, opening)
        strike_t = -1.0
        if self._flat:
            lid = strikes.LIDS[self._alliance_name[robot]] if passes else -1
            strike_t = self._strike_time(p0, v0, lid)
            if passes and 0.0 <= strike_t < t_open:
                passes = False
        arrival_tick = tick + max(1, int(round(t_open / TICK_DT))) if passes else None
        miss = None if passes else self._miss_alongside(p0, opening, off)

        # G407 (manual p65) is a SCORING rule, not an interlock: the ball flies either way.
        in_zone = self._bumper_in_alliance_zone(pose4, robot)
        at_hub = self._at_hub(robot, opening)
        fired = self._fuel.begin_flight(robot)  # pops the front of the path FIFO.
        self._flights.append(
            _Flight(
                ball=fired,
                robot=robot,
                alliance=self._alliance[robot],
                alliance_name=self._alliance_name[robot],
                p0=p0,
                v0=v0,
                launch_tick=tick,
                score=bool(match_running and in_zone),
                match_start_tick=match_start_tick if match_running else -1,
                arrival_tick=arrival_tick,
                miss_off=miss,
                strike_t=strike_t,
                at_hub=at_hub,
            )
        )
        self._notify_fired(robot, fired)
        self.last_launch[fired] = tick, robot, at_hub
        opponent = self._alliance[robot].opponent
        if self._old_rules:
            strict = self._sc.policy is ShotPolicy.MISS_EJECT or robot == self._legal
            if strict and (at_hub or passes) and not in_zone and match_running:
                fsm.score.register_foul(opponent, FoulLevel.MAJOR)
                self._pending_foul = (robot, opponent.value)
        elif self._referee is not None and match_running:
            book, rules = self._referee
            side = fouls.RED if opponent is Alliance.BLUE else fouls.BLUE
            if fouls.launched(book, rules, 0, robot, side, bool(in_zone), bool(passes)):
                self._pending_foul = (robot, opponent.value)
        if not at_hub and not passes:
            return ShotResult.FIRED, (fired, -1, False)
        return ShotResult.FIRED, (fired, arrival_tick if passes else -1, bool(passes))

    def _scattered(self, robot: int, azimuth: float, speed: float) -> tuple[float, float]:
        far = self.scatter[robot] * np.sqrt(-2.0 * np.log(1.0 - self.scatter_rng.random()))
        way = 2.0 * np.pi * self.scatter_rng.random()
        return (azimuth + SPREAD[0] * far * np.cos(way),
                speed * (1.0 + SPREAD[1] * far * np.sin(way)))  # fmt: skip

    def _recirc_delay_ticks(self) -> int:
        return max(1, int(round(self._rc.processing_delay / TICK_DT)))

    def _recirculate(self, data: mujoco.MjData, fl: _Flight, rng: np.random.Generator) -> None:
        """Eject a flighted ball from a seeded-random one of the 4 hub exits into the
        NEUTRAL ZONE (IN_FLIGHT->IN_PLAY; manual p23, M3), the way that exit points. RNG:
        1 integer (exit) + 2 uniforms (jitter). Lateral jitter spreads it along y; the modest
        exit speed keeps its coast inside the neutral zone."""
        self.last_launch.pop(fl.ball, None)
        exits, ways = self._hub_exits[fl.alliance_name]
        idx = int(rng.integers(0, 4))
        pos, (wx, wy) = exits[idx].copy(), ways[idx]
        speed = self._rc.exit_speed + self._rc.exit_speed_jitter * rng.uniform(-1.0, 1.0)
        lateral = self._rc.exit_lateral_jitter * rng.uniform(-1.0, 1.0)
        vel = np.array([wx * speed, wy * speed + lateral, 0.0])
        self._fuel.recirculate(data, fl.ball, pos, vel)
        if self._referee is not None:
            fouls.released(self._referee[0], 0, fl.ball)

    # -- introspection (HUD / tests) ---------------------------------------------------

    @property
    def in_flight_count(self) -> int:
        return sum(1 for fl in self._flights if fl.scored is None and not fl.done)

    def pending_flights(self) -> list[_Flight]:
        return list(self._flights)
