"""Abstracted shooting: shot validity + flight/arrival/recirculation scheduling
(DESIGN §3.6, §3.7; mechanism rebuild).

Mechanism rebuild (Adam's spec): there is NO shoot button and NO hopper. A ball intaked
flows through the robot's path ("intestine", intake.py) and AUTO-FIRES out the turret when
it reaches the end. The IntakeSystem produces per-tick ``FireRequest``s (front balls ready
to leave the turret); this system evaluates each one's validity and fires it — a valid shot
flies to the hub, an invalid auto-fire DRIBBLE-EJECTS low+slow out the turret (the net
blocks an out-of-zone launch; drivers just keep collecting), or HOLDS at the path end when
``mechanism.eject_invalid=False``. ``shooting.manual_fire=True`` restores button-gating
(a ready ball waits for ``Controls.shoot``); the default (``False``) ignores ``shoot``.

Firing is fire-rate limited per robot. Validity has three POSITION gates (DESIGN §3.6)
and, on top of them, the MECHANISM gates and the accuracy model of ``core/shooter.py``:
the flywheel must be spun up and the turret on target for the indexer to feed at all, and
a shot that clears both gates still has to survive its residual aim error, residual wheel
speed and the chassis yaw rate it was released at. The position gates:

  (a) **G407** -- the robot's bumper box must be at least partially inside its own
      ALLIANCE ZONE rectangle (from the field TOML zones). Manual p65: a robot may not
      launch into its HUB unless its BUMPERS are partially or fully within its own
      ALLIANCE ZONE.
  (b) **LOS** -- a MuJoCo ray from the turret muzzle point toward the own HUB opening is
      not blocked by another robot's body. The ray is cast *horizontally* (plan view) at
      the turret's own height toward the hub opening XY, with ``flg_static=False`` so
      *field elements never block* the shot: the real hub has a net/geometry that makes a
      legal alliance-zone launch arc over the field into the 1.83 m opening (manual p22),
      so the only thing that can foul a shot in this abstraction is another *robot*
      physically in the launch line. Casting horizontally at body-center height keeps the
      ray inside the robot collision boxes so occlusion is meaningful. The shooter's own
      body is excluded. LOS is disableable (``shooting.los_check``) because the real robot
      code has no LOS gate (robot_code.md §9) -- it is a sim gameplay abstraction.
  (c) **range/pose envelope** -- turret->hub-opening distance within
      [``min_range``, ``max_range``].

Valid shot -> ``fuel.begin_flight`` (HOPPERED->IN_FLIGHT); arrival is scheduled at
``t_launch + flight_a * d + flight_b`` seconds; at arrival
``MatchFSM.register_fuel_arrival(alliance, t_arrival)`` decides scoring -- unless the
accuracy draw at release marked the shot INACCURATE, in which case the ball misses the
opening and never reaches the FSM. Whether it scored or missed, the ball recirculates after
``recirculation.processing_delay`` seconds out of a seeded-random one of the 4 HUB base
exits (IN_FLIGHT->IN_PLAY) -- an errant shot still ends up on the field via the hub
structure, which is the same bookkeeping.

Invalid auto-fire -> ``mechanism.eject_invalid``: ``True`` (default) DRIBBLE-EJECTS the ball
low+slow out the turret (rejoins IN_PLAY next to the robot, deterministic pose) with NO foul
and NO flight — the real net blocks an out-of-zone launch and drivers just keep collecting.
``False`` HOLDS the ready ball at the path end until the shot becomes valid. The legacy G407
foul path is preserved for ``shooting.policy == miss_eject``: an out-of-zone dribble under
that policy still credits a MAJOR foul to the *opponent* (DESIGN §3.7, manual Table 6-6).

Determinism (DESIGN §3.1): all randomness draws from an injected ``numpy.Generator`` child
stream in a documented call order (see ``ShootingSystem.tick``). Time is tick-driven; the
scheduler stores integer arrival/recirc ticks so replays are bit-exact.

Purity: mujoco + numpy + config + core only. No renderer, no GL.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

import mujoco
import numpy as np

from pwrdrive.config.models import Alliance as ConfigAlliance
from pwrdrive.config.models import Config, ShotPolicy
from pwrdrive.core.fuel import FuelSystem
from pwrdrive.core.match import TICK_DT, MatchFSM
from pwrdrive.core.model import FieldData
from pwrdrive.core.scoring import Alliance, FoulLevel
from pwrdrive.core.shooter import ShooterSystem, wrap_pi

# Config-alliance ("blue"/"red") -> scoring Alliance enum ("B"/"R").
_ALLIANCE_MAP = {ConfigAlliance.BLUE: Alliance.BLUE, ConfigAlliance.RED: Alliance.RED}


class ShotResult(enum.Enum):
    """Outcome of a fire request this tick (for the event stream + tests)."""

    NONE = "NONE"  # nothing to fire, or fire-rate blocked, or manual_fire w/o trigger.
    FIRED = "FIRED"  # valid shot -> ball in flight to the hub.
    DRIBBLE = "DRIBBLE"  # invalid auto-fire -> ball dribble-ejects low+slow out the turret.
    HELD = "HELD"  # invalid + eject_invalid=False (or manual_fire w/o trigger): ball waits.


@dataclass(frozen=True)
class ShotEvent:
    """One shooting event (arrival/recirc are separate scheduled events).

    ``kind`` is a ShotResult for shoot attempts, or the strings ``"ARRIVAL"`` /
    ``"RECIRC"`` / ``"FOUL_G407"`` for scheduled/side events. ``data`` carries a small
    immutable tuple for the recording stream: ``FIRED`` -> ``(ball, arrival_tick,
    accurate)``, ``ARRIVAL`` -> ``(ball, alliance, scored, accurate)``, ``DRIBBLE`` ->
    ``(ball, reason)``, ``HELD`` -> ``(reason,)``."""

    tick: int
    robot: int
    kind: str
    data: tuple = ()


@dataclass
class _Flight:
    """A ball in flight: bookkeeping for arrival + recirculation scheduling.

    ``arrival_tick`` / ``recirc_tick`` are SIM ticks (free-running, monotonic) so the
    scheduler and the recording event stream stay bit-exact regardless of when the match
    started. ``score`` records whether this shot is scoring-eligible: a shot fired while
    the match was not running (PRE_MATCH practice / after match end) still flies and
    recirculates for the visuals but must never touch ScoreState (B2). ``match_start_tick``
    is captured at fire time so the arrival's ENABLED time (match-relative) can be recovered
    when the arrival resolves — the FSM assesses scoring on enabled time, not sim time."""

    ball: int
    robot: int
    alliance: Alliance
    alliance_name: str  # "blue"/"red" for the hub-exit geometry.
    arrival_tick: int  # SIM tick the ball reaches the hub.
    score: bool  # False for a pre/post-match shot: flies + recirculates but scores nothing.
    match_start_tick: int  # sim tick AUTO began (for enabled-time arrival); -1 if not running.
    accurate: bool = True  # False: the shot physically missed the opening (shooter.py).
    scored: bool | None = None  # set at arrival (always False for a non-scoring flight).
    recirc_tick: int | None = None  # set at arrival.


class ShootingSystem:
    """Per-Sim shooting + flight scheduler over the FuelSystem and MatchFSM.

    Called once per control tick, AFTER ``MatchFSM.update`` and BEFORE controls are
    applied to the drivetrain (so shot legality reads the pose the shot is taken from).
    Owns no clock: the Sim passes the current control ``tick``.
    """

    def __init__(self, config: Config, fuel: FuelSystem, field: FieldData):
        self._config = config
        self._sc = config.shooting
        self._rc = config.recirculation
        self._fuel = fuel
        self._field = field
        self._n = config.num_robots
        self._radius = config.fuel.diameter / 2.0
        self.shooter = ShooterSystem(config.shooter, self._n, TICK_DT)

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

        # Precompute the 4 hub base exit poses per alliance name (world frame).
        self._hub_exits: dict[str, np.ndarray] = {
            name: self._compute_hub_exits(name) for name in ("blue", "red")
        }

        # Model + per-robot COLLISION-BOX geom ids for the LOS occlusion test are filled
        # by bind_model once the model is available.
        self._model: mujoco.MjModel | None = None
        self._robot_body_id: np.ndarray | None = None
        self._robot_box_geom: list[int] = []

        self.reset()

    def bind_model(self, model: mujoco.MjModel, robot_body_ids: list[int]) -> None:
        """Give the shooter the compiled model + robot body ids (for LOS raycasts)."""
        self._model = model
        self._robot_body_id = np.asarray(robot_body_ids, dtype=np.int32)
        # The LOS occlusion test rays against each robot's bumper-box COLLISION geom
        # only (see _los_clear). Cache the geom ids once.
        self._robot_box_geom = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"robot{i}_box")
            for i in range(self._n)
        ]

    def reset(self) -> None:
        self._cooldown = np.zeros(self._n, dtype=np.int32)
        self._flights: list[_Flight] = []
        self._pending_foul: tuple[int, str] | None = None
        self._yaw_rate = np.zeros(self._n)
        self.shooter.reset()

    def arm(self, pose4: np.ndarray, path_counts: np.ndarray) -> None:
        """Bring the shooter to its steady state for the settled reset pose (see
        ``ShooterSystem.snap_to``). Called at the END of ``Sim.reset``, after the settle,
        so the wheels and the turret start from the pose the episode actually begins at."""
        if not self._config.shooter.start_ready:
            self.shooter.spin_down()
            return
        self.shooter.snap_to(*self._aim_inputs(pose4, path_counts))

    def _aim_inputs(self, pose4: np.ndarray, path_counts) -> tuple[np.ndarray, ...]:
        """(distance, robot-frame hub bearing, armed) for every robot."""
        dist = np.array([self._turret_distance_to_hub(pose4, i) for i in range(self._n)])
        bearing = np.array([self._hub_bearing(pose4, i) for i in range(self._n)])
        armed = np.asarray(path_counts, dtype=np.int64) > 0
        return dist, bearing, armed

    # -- geometry helpers --------------------------------------------------------------

    def _compute_hub_exits(self, alliance_name: str) -> np.ndarray:
        """The 4 HUB base exit spawn points (world x,y,z), all on the NEUTRAL-facing face.

        Manual p23 (M3): the hub's recirculation exits are at the base of the face that
        looks onto the NEUTRAL ZONE, so recirculated fuel re-enters the neutral zone (never
        the shooter's own alliance zone). All 4 exits therefore sit just outside the single
        neutral-facing face, spread evenly across it (along the face's y-extent). The
        recirculation picks one uniformly (seeded) and ejects it INTO the neutral zone
        (direction handled in ``_recirculate``). Order is stable (top -> bottom of the face)
        for determinism."""
        h = self._field.hub(alliance_name)
        cx, cy = h["center"]
        hx, hy, _ = h["half"]
        # Push the exit spawn clear of the hub face AND of the fuel that tends to pile up
        # right at the neutral-facing face: recirculated balls spawn a ball-clearance beyond
        # the face so a fresh eject does not spawn overlapping a resting ball (which the
        # solver would otherwise resolve as a violent launch). One diameter of extra
        # standoff empties the spawn cell without pushing the ball out of the neutral zone.
        inset = self._rc.exit_inset + self._radius + 2.0 * self._radius
        z = self._radius + 0.002
        fx, _ = self._field.center
        # Neutral-zone direction along x (toward field center from this hub).
        nx = 1.0 if fx >= cx else -1.0
        # All 4 exits on the neutral-facing face plane, spread WIDE across the face along y
        # so the four spawn cells are well separated (avoids exit-on-exit stacking) while
        # staying within the face's y-extent.
        face_x = cx + nx * (hx + inset)
        offsets = np.array([-0.85, -0.3, 0.3, 0.85]) * hy
        exits = np.array([[face_x, cy + oy, z] for oy in offsets])
        return exits

    def _turret_point(self, pose4: np.ndarray, robot: int) -> np.ndarray:
        """World-frame turret muzzle point for `robot` from its (x,y,z,yaw) pose."""
        rx, ry, rz, yaw = pose4[robot]
        ox, oy, oz = self._sc.turret_offset
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([rx + c * ox - s * oy, ry + s * ox + c * oy, rz + oz])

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
        x_min, y_min, x_max, y_max = self._field.alliance_zone(self._alliance_name[robot])
        return rx + ax >= x_min and rx - ax <= x_max and ry + ay >= y_min and ry - ay <= y_max

    def _los_clear(self, data: mujoco.MjData, pose4: np.ndarray, robot: int) -> bool:
        """LOS: is the plan-view turret->hub line clear of *other robots*? (see module doc).

        The ray runs horizontally at the turret's own height (a plan-view occlusion test)
        toward the hub opening's XY and is tested against the OTHER robots' bumper-box
        COLLISION geoms only (``robot<i>_box``), via per-geom ``mju_rayGeom`` casts.
        Casting horizontally at body-center height keeps the ray inside the robot collision
        boxes, so a robot physically between the shooter and the hub blocks the shot --
        while the ball's real arc up to the 1.83 m opening is the hub-net abstraction
        (documented). Field elements never block (they are not in the test set), matching
        the manual's alliance-zone launch semantics.

        Explicit per-box casts (NOT a scene-wide ``mj_ray``) are load-bearing: a scene ray
        also hits the *visual* mesh geoms (the shooter's own chassis mesh lives on a CHILD
        body, so ``bodyexclude`` does not cover it) and loose fuel balls -- with CAD meshes
        enabled a scene-wide ray self-blocked at ~0.08 m and refused EVERY shot (the first
        real-session bug). LOS legality is defined against robot collision geometry only."""
        if not self._sc.los_check or self._model is None:
            return True
        pnt = self._turret_point(pose4, robot)
        opening = self._field.hub_opening_center(self._alliance_name[robot], self._sc.hub_opening_z)
        # Plan-view target: hub opening XY, held at the turret's z (horizontal ray).
        target = np.array([opening[0], opening[1], pnt[2]])
        vec = target - pnt
        dist_to_hub = float(np.linalg.norm(vec))
        if dist_to_hub < 1e-6:
            return True
        vec = vec / dist_to_hub
        for j, gid in enumerate(self._robot_box_geom):
            if j == robot or gid < 0:
                continue
            hit = mujoco.mju_rayGeom(
                data.geom_xpos[gid],
                data.geom_xmat[gid],
                self._model.geom_size[gid],
                pnt,
                vec,
                int(mujoco.mjtGeom.mjGEOM_BOX),
            )
            if 0.0 <= hit < dist_to_hub - 1e-6:
                return False
        return True

    def _turret_distance_to_hub(self, pose4: np.ndarray, robot: int) -> float:
        pnt = self._turret_point(pose4, robot)
        target = np.array(
            self._field.hub_opening_center(self._alliance_name[robot], self._sc.hub_opening_z)
        )
        return float(np.linalg.norm(target - pnt))

    def _hub_bearing(self, pose4: np.ndarray, robot: int) -> float:
        """Robot-frame azimuth of the own hub opening — the turret's commanded angle.

        This is where the chassis enters the turret problem: the bearing is recomputed from
        the just-rotated pose every tick, so a yawing chassis presents the turret with a
        moving target it has to chase at ``-yaw_rate``."""
        pnt = self._turret_point(pose4, robot)
        opening = self._field.hub_opening_center(self._alliance_name[robot], self._sc.hub_opening_z)
        world = np.arctan2(opening[1] - pnt[1], opening[0] - pnt[0])
        return float(wrap_pi(world - pose4[robot, 3]))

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
    ) -> list[ShotEvent]:
        """Advance shooting by one control tick. Returns the events emitted this tick.

        Mechanism rebuild: there is no shoot button. The IntakeSystem produces
        ``fire_requests`` — front balls that finished transit with a clear path and are
        ready to leave the turret. Each is fired here: a VALID shot (own zone + LOS + range)
        flies to the hub; an INVALID auto-fire DRIBBLE-EJECTS low+slow out the turret
        (``mechanism.eject_invalid=True``, the default — the real net blocks an out-of-zone
        launch, drivers just keep collecting) or HOLDS at the path end
        (``eject_invalid=False``). With ``shooting.manual_fire=True`` a ready ball only fires
        when ``shoot[robot]`` is asserted (a future policy-control seam); otherwise ``shoot``
        is ignored (auto-fire). Every fired/dribbled ball is reported back to the intake via
        ``self._on_fired`` (bound by the Sim) so the path FIFO stays consistent.

        ``tick`` is the SIM tick (free-running) used for all scheduling and recording
        alignment. Scoring is assessed on ENABLED time (B2): the FSM runs on
        ``tick - match_start_tick`` while the match is running, so a flight's arrival is
        registered at its match-relative time. ``match_running`` gates whether a *new* shot
        this tick is scoring-eligible: a shot fired in PRE_MATCH practice (or after match
        end) still flies + recirculates for the visuals, but never touches ScoreState or the
        game-data latch.

        ``yaw_rate`` (N,) is the chassis yaw rate this tick, the third input to the shot
        outcome (defaults to zeros so a direct-call test can exercise validity alone).

        RNG call order (deterministic, DESIGN §3.1): arrivals due this tick resolve first
        (no draws); then fire requests are processed in the order the intake produced them
        (robot index order) — each LAUNCHED shot draws exactly 1 uniform for its accuracy
        roll, a refused or dribbled one draws nothing (both are deterministic); then
        recirculations due this tick each draw, in flight-order: 1 integer (exit pick) +
        2 uniforms (speed jitter, lateral jitter).
        """
        events: list[ShotEvent] = []

        # Cooldowns tick down.
        np.maximum(self._cooldown - 1, 0, out=self._cooldown)

        # 0) Flywheel + turret advance one control tick, BEFORE any fire request is judged:
        # a shot is released from the mechanism state the tick it leaves, not the previous.
        omega = np.zeros(self._n) if yaw_rate is None else np.asarray(yaw_rate, dtype=float)
        self._yaw_rate = omega
        dist, bearing, armed = self._aim_inputs(pose4, self._fuel.hopper_counts())
        self.shooter.update(dist, bearing, armed)

        # 1) Resolve arrivals due at this tick (scoring assessment via the FSM).
        for fl in self._flights:
            if fl.scored is None and tick >= fl.arrival_tick:
                if not fl.accurate:
                    # Physically errant: the ball reached the hub structure but not the
                    # opening, so the FSM never assesses it (no FUEL_SCORED/FUEL_MISSED —
                    # those mean "arrived at a hub that wasn't active", a different story
                    # the driver is told differently). It still recirculates.
                    fl.scored = False
                elif fl.score:
                    # Enabled (match-relative) arrival time — the FSM assesses on this,
                    # NOT the free-running sim time (B2). A pre-match free-drive of any
                    # length does not shift the assessment window.
                    enabled_arrival_tick = fl.arrival_tick - fl.match_start_tick
                    t_arrival = max(0, enabled_arrival_tick) * TICK_DT
                    fl.scored = fsm.register_fuel_arrival(fl.alliance, t_arrival)
                else:
                    # Non-scoring flight (fired while the match was not running): the ball
                    # physically reaches the hub and recirculates, but no scoring assessment
                    # and no FUEL_SCORED/MISSED event touch the game-data latch.
                    fl.scored = False
                fl.recirc_tick = fl.arrival_tick + self._recirc_delay_ticks()
                events.append(
                    ShotEvent(
                        tick,
                        fl.robot,
                        "ARRIVAL",
                        data=(fl.ball, fl.alliance.value, bool(fl.scored), bool(fl.accurate)),
                    )
                )

        # 2) Process fire requests, in the order the intake produced them (robot index order).
        for req in fire_requests:
            i = req.robot
            # manual_fire gate: a ready ball only leaves when the trigger is asserted.
            if self._sc.manual_fire and not (i < len(shoot) and bool(shoot[i])):
                events.append(ShotEvent(tick, i, ShotResult.HELD.value, data=("manual",)))
                continue
            self._pending_foul = None
            result, result_data = self._fire_request(
                data, tick, pose4, i, int(req.ball), fsm, rng, match_running, match_start_tick
            )
            if result is not ShotResult.NONE:
                events.append(ShotEvent(tick, i, result.value, data=result_data))
            if self._pending_foul is not None:
                robot, opp = self._pending_foul
                events.append(ShotEvent(tick, robot, "FOUL_G407", data=(opp, 15)))
                self._pending_foul = None

        # 3) Recirculate flights whose processing delay has elapsed.
        still: list[_Flight] = []
        for fl in self._flights:
            if fl.recirc_tick is not None and tick >= fl.recirc_tick:
                self._recirculate(data, fl, rng)
                events.append(
                    ShotEvent(tick, fl.robot, "RECIRC", data=(fl.ball, fl.alliance.value))
                )
            else:
                still.append(fl)
        self._flights = still

        return events

    # The intake registers these callbacks (bound by the Sim) so a fired/dribbled ball is
    # dropped from the path bookkeeping. No-op by default (direct-call tests may skip them).
    def bind_intake(self, on_fired, on_dribbled=None) -> None:
        """Give the shooter the intake's ``on_fired(robot, ball)`` (path cleanup) and optional
        ``on_dribbled(robot, ball)`` (recapture-cooldown arm) callbacks."""
        self._on_fired = on_fired
        self._on_dribbled = on_dribbled

    def _notify_fired(self, robot: int, ball: int) -> None:
        cb = getattr(self, "_on_fired", None)
        if cb is not None:
            cb(robot, ball)

    def _notify_dribbled(self, robot: int, ball: int) -> None:
        cb = getattr(self, "_on_dribbled", None)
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
        rng: np.random.Generator,
        match_running: bool,
        match_start_tick: int,
    ) -> tuple[ShotResult, tuple]:
        """Fire one ready front ball. Returns ``(result, event_data)``:
          * FIRED    -> ``(ball, arrival_tick)`` (valid shot in flight; HUD tracer window);
          * DRIBBLE  -> ``(reason,)`` invalid auto-fire, ball dribbled out low+slow;
          * HELD     -> ``(reason,)`` invalid + eject_invalid=False, ball waits at path end;
          * NONE     -> fire-rate cooldown or shooting disabled (ball stays ready).
        ``reason`` in ``("zone", "range", "los", "spinup", "aim")`` so the app can tell the
        driver WHY."""
        if not self._sc.enabled:
            return ShotResult.NONE, ()
        if self._cooldown[robot] > 0:
            return ShotResult.NONE, ()
        # The ball must actually be the front of the path (defensive; the intake guarantees it).
        if not self._fuel.hoppers[robot] or self._fuel.hoppers[robot][0] != ball:
            return ShotResult.NONE, ()

        # Validity gates (same as before the rebuild): own zone + LOS + range.
        in_zone = self._bumper_in_alliance_zone(pose4, robot)
        dist = self._turret_distance_to_hub(pose4, robot)
        in_range = self._sc.min_range <= dist <= self._sc.max_range
        los_ok = self._los_clear(data, pose4, robot)
        valid = in_zone and in_range and los_ok

        if valid:
            # Mechanism gates, evaluated only once the POSITION is legal (an out-of-position
            # ball leaves the robot either way — the mechanism state is not what stopped it).
            # These mirror ContinuousShooter.java:115-123: the indexer feeds only when the
            # turret's aim time left is <= 20 ms AND both wheels are inside the spun-up band.
            # A ball blocked here HOLDS at the path end and retries next tick, exactly as the
            # real indexer stalls, regardless of eject_invalid.
            sc = self._config.shooter
            if sc.enabled:
                if not bool(self.shooter.spun_up()[robot]):
                    return ShotResult.HELD, ("spinup",)
                if not bool(self.shooter.aim_ready()[robot]):
                    return ShotResult.HELD, ("aim",)
            # Fire-rate cooldown applies to actual launches (auto-fire cadence).
            self._cooldown[robot] = self._cooldown_ticks
            omega = float(self._yaw_rate[robot]) if robot < len(self._yaw_rate) else 0.0
            accurate = True
            if sc.enabled:
                p_hit = self.shooter.hit_probability(robot, dist, omega)
                accurate = bool(rng.uniform() < p_hit)
                self.shooter.on_shot(robot)
            fired = self._fuel.begin_flight(robot)  # pops the front of the path FIFO.
            flight_time = self._sc.flight_a * dist + self._sc.flight_b
            arrival_tick = tick + max(1, int(round(flight_time / TICK_DT)))
            self._flights.append(
                _Flight(
                    ball=fired,
                    robot=robot,
                    alliance=self._alliance[robot],
                    alliance_name=self._alliance_name[robot],
                    arrival_tick=arrival_tick,
                    score=match_running,
                    match_start_tick=match_start_tick if match_running else -1,
                    accurate=accurate,
                )
            )
            self._notify_fired(robot, fired)
            return ShotResult.FIRED, (fired, arrival_tick, accurate)

        # Invalid auto-fire. Reason, most-actionable first.
        reason = "zone" if not in_zone else ("range" if not in_range else "los")

        # eject_invalid=False: hold the ball at the path end until the shot becomes valid.
        if not self._config.mechanism.eject_invalid:
            return ShotResult.HELD, (reason,)

        # eject_invalid=True (default, Adam's "immediately shoots"): dribble the ball out the
        # turret low+slow — it rejoins IN_PLAY next to the robot. No foul, no flight (the net
        # blocks an out-of-zone launch; drivers keep collecting). One exception preserves the
        # legacy G407 foul path for policy=miss_eject: an out-of-zone dribble under that
        # policy credits a MAJOR foul to the opponent (manual Table 6-6).
        self._cooldown[robot] = self._cooldown_ticks
        dribbled = self._dribble_eject(data, pose4, robot)
        # Arm the per-ball recapture cooldown so this robot can't immediately re-intake the
        # ball it just dribbled (washing-machine fix), then drop it from the path bookkeeping.
        self._notify_dribbled(robot, dribbled)
        self._notify_fired(robot, dribbled)
        if (
            self._config.shooting.policy is ShotPolicy.MISS_EJECT
            and not in_zone
            and match_running
        ):
            opponent = self._alliance[robot].opponent
            fsm.score.register_foul(opponent, FoulLevel.MAJOR)
            # Emit alongside the DRIBBLE event (the caller appends the DRIBBLE itself).
            self._pending_foul = (robot, opponent.value)
        # Data carries (ball, reason): the ball id lets the Sim's fuel-state-diff synthesis
        # tell a DRIBBLE (HOPPERED->IN_PLAY out the turret) apart from an EXTAKE (Unclog).
        return ShotResult.DRIBBLE, (dribbled, reason)

    def _dribble_eject(self, data: mujoco.MjData, pose4: np.ndarray, robot: int) -> int:
        """Dribble the front path ball out the turret low+slow (HOPPERED->IN_PLAY),
        deterministic pose just ahead of the turret at carpet level (no seeded randomness —
        a dribble is a deterministic physical event, keeps the RNG stream tidy). Returns id."""
        mc = self._config.mechanism
        rx, ry, rz, yaw = pose4[robot]
        ox, oy, _ = self._sc.turret_offset
        c, s = np.cos(yaw), np.sin(yaw)
        px = rx + c * (ox + mc.dribble_offset) - s * oy
        py = ry + s * (ox + mc.dribble_offset) + c * oy
        pos = np.array([px, py, self._radius + 0.03])
        # Low + slow forward roll (Adam: "low and slow"). A gentle arc, no launch.
        vel = np.array([c * mc.dribble_speed, s * mc.dribble_speed, 0.2])
        return self._fuel.dribble_front(data, robot, pos, vel)

    def _recirc_delay_ticks(self) -> int:
        return max(1, int(round(self._rc.processing_delay / TICK_DT)))

    def _recirculate(self, data: mujoco.MjData, fl: _Flight, rng: np.random.Generator) -> None:
        """Eject a flighted ball from a seeded-random one of the 4 hub base exits into the
        NEUTRAL ZONE (IN_FLIGHT->IN_PLAY; manual p23, M3). RNG: 1 integer (exit) + 2
        uniforms (jitter). The ejection is PERPENDICULAR to the neutral-facing face — straight
        across the center line into the neutral zone (+x for a blue hub, -x for red) — so a
        recirculated ball always re-enters the neutral zone and never the shooter's own
        alliance zone. Lateral jitter spreads it along y; the modest exit speed keeps its
        coast inside the neutral zone."""
        exits = self._hub_exits[fl.alliance_name]
        idx = int(rng.integers(0, 4))
        pos = exits[idx].copy()
        # Direction: straight into the neutral zone along x (toward field center from the
        # hub). nx is +1 for the blue hub (neutral is at larger x) and -1 for red.
        h = self._field.hub(fl.alliance_name)
        cx, _ = h["center"]
        fx, _ = self._field.center
        nx = 1.0 if fx >= cx else -1.0
        speed = self._rc.exit_speed + self._rc.exit_speed_jitter * rng.uniform(-1.0, 1.0)
        lateral = self._rc.exit_lateral_jitter * rng.uniform(-1.0, 1.0)
        vel = np.array([nx * speed, lateral, 0.0])
        self._fuel.recirculate(data, fl.ball, pos, vel)

    # -- introspection (HUD / tests) ---------------------------------------------------

    @property
    def in_flight_count(self) -> int:
        return sum(1 for fl in self._flights if fl.scored is None)

    def pending_flights(self) -> list[_Flight]:
        return list(self._flights)
