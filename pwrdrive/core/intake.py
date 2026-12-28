"""Physical intake capture + flow-through path ("intestine") — the REAL FRC 4765 mechanism
(DESIGN §3.6, mechanism rebuild; robot_code.md §8).

Adam's ground truth (verbatim): "when intake is down, it intakes then immediately shoots,
there is no separate control for that, we don't have a hopper. if you intake, it goes
through the intestine and then immediately shoots. sometimes balls either get stuck in the
intake or at the end of the intestine, but nothing intaking another ball doesn't fix (the
ball shoves both balls through, although sometimes the shovy ball then gets stuck itself)."

The path is a place, not a timer
--------------------------------
``mechanism.path_points`` is the intestine's route through the robot as a polyline in the
robot body frame, mouth first, turret muzzle last. Arc length ``s`` along it is the queue
coordinate. Every ball the robot holds has an ``s``; ``s = 0`` is the mouth, ``s = L`` is
the muzzle, and ``s < 0`` is a ball still hanging out of the intake. Two consequences:

  * The queue is SERIAL. Balls advance at ``L / transit_time`` but no ball may come within
    one fuel diameter of the one ahead of it, so a full path feeds slower than an empty
    one, and a jammed ball is a wall everything behind it stacks up against. There are no
    per-ball timers to run in parallel.
  * A carried ball is a VISIBLE OBJECT at its own arc length, not a teleport to an
    off-field slot. ``place_carried`` writes each held ball's qpos to the world point at
    its ``s`` every control tick. It stays contact-free and gravity-compensated exactly as
    a parked ball is (fuel.py), so it costs nothing in the solver — the cheapness argument
    for parking was never about *where* the ball sits, only about it being out of
    broadphase. Measured cost of animating instead of parking: see the module test.

Capture is a contact test against the real collider
----------------------------------------------------
The intake has been collision geometry since e45eb67: a capsule whose pose is a function of
the live wrist angle (``model.intake_collider_pose``). Fuel is masked off it (MASK_INTAKE
vs MASK_WORLD) so the roller cannot bat balls away, so capture does that geometry itself —
a ball is eligible when its centre is within ``INTAKE_RADIUS + ball_radius + capture_reach``
of the capsule SEGMENT. A raised or mid-transit wrist geometrically cannot reach a ball on
the carpet, and a ball in clear air ahead of the bumper is not ingested.

Given contact, the seeded per-tick roll is SPEED- and ANGLE-dependent (Adam, on hardware
feel): full rate up to ``capture_v_good``, decaying above it because the roller cannot
accelerate the ball before it is overrun; multiplied by a cosine lobe on the angle between
the chassis velocity and the intake's own +x, because strafing sweeps a ball along the
roller bar and out the side; and with a jam-at-intake penalty that grows as the approach
speed falls to zero, because nothing then drives the ball through.

INSIDE the band a failed roll changes nothing — the ball stays in the mouth and is rolled
again next tick, which is the roller visibly working on it, and capture follows within a
few ticks. ABOVE the band (``bounce_min_v``, which is the same physical threshold as
``capture_v_good`` and must be kept equal to it) a failure means the ball was OVERRUN, and
it is squeezed out of the mouth: forward with the chassis, sideways past the end of the
roller bar, and up off the roller face. It has to leave sideways. The robot is still driving
over it, so an eject that merely reverses the ball parks it against the bumper and the robot
re-plows it for the whole refractory — which is what the mechanism used to do, and what it
looked like was the roller running with a ball touching it and nothing happening for a third
of a second.

A ball joins the queue at the arc length it is ALREADY AT, not at ``s = 0``: the roller
reaches several centimetres past the mouth reference point, so entering at zero threw the
ball forward at the instant of capture and then pulled it back.

Each ball in the path carries a PATH SUBSTATE:

    MOVING          transiting the intestine, advancing until blocked or at the end.
    JAMMED_INTAKE   stuck in the intake mouth (seeded roll at capture).
    JAMMED_END      stuck at the intestine end (seeded roll on reaching ``s = L``).
    READY           at the end and free to leave; auto-fires this tick, or holds here
                    under ``shooting.manual_fire`` until ``Controls.shoot``.
    STAGED          preload held at rest in PRE_MATCH — transit does not start until match
                    start (or until the driver runs the intake in practice, which un-stages
                    everything). Prevents preloads self-firing before the AUTO volley (B1).

Auto-fire: the FRONT ball, on reaching ``s = L`` unjammed, AUTO-FIRES out the turret (no
shoot button — Adam's "immediately shoots"). Firing legality (own zone + LOS + range) is
the ShootingSystem's call; a valid shot flies to the hub, an invalid one dribble-ejects
low+slow (``mechanism.eject_invalid``).

Jams need a shove, and the shove needs a new ball
--------------------------------------------------
A jammed ball does not move and blocks everything behind it. NOTHING clears it on its own:
no timer, no cooldown, no "the path holds two balls so it must be fine". A jam clears only
when the MOST RECENTLY INTAKED ball — the only one the roller is still driving — has
physically closed up against the jammed chain, every gap from it to the jam within one
diameter. Then the whole chain ahead of it releases at once ("the ball shoves both balls
through") and it rolls ``jam_shover_rate`` to jam itself in turn. The shove is spent: one
new ball buys one shove, and the next one has to be intaked to buy another.

Only one ball may hang out of the mouth (``s >= -pitch``), so a jam at the intake plus a
shover that jams itself is a genuine dead end — the driver's way out is extake, which is
exactly what the real ``Unclog`` button is for.

What a policy is allowed to see
--------------------------------
Ball count in the path is PROVABLY UNOBSERVABLE on the real robot (docs/mechanism_parameters
.md §2: no ball sensor, no roller encoder, no limit switch anywhere in the path; three
independent tests over 1 420 s of roller-on time all negative). So is jam state — every
FAULT/* and STALL_WARNING bit is false in all 35 March logs. Those two are exposed as
PRIVILEGED state (``robot_hopper``, ``robot_path_jammed``) for reward shaping and for a
critic, and must not be fed to a policy that has to run on hardware.

What the real robot CAN see is exposed alongside them:

  * ``robot_shot_exit`` — a ball left the turret this tick. Real analog: the flywheel
    velocity dip, the one per-ball event in the logs (395 inter-shot gaps segmented in
    docs/mechanism_parameters.md §3; ``ShooterSubsystem.periodic`` logs velocity).
  * ``robot_feed_dry`` — control ticks the roller has been commanded and deployed with no
    turret exit. Reconstructible on hardware from the wrist absolute encoder, the roller
    command the robot issued itself, and those flywheel dips. It is what a driver actually
    reads a jam off: "I've been intaking for a second and nothing has come out."

Extake (X) is the real ``Unclog`` (robot_code.md §8): while held, the roller and the index
both run in reverse, so the column is driven back toward the intake and the ball nearest the
MOUTH comes out, one per ``extake_interval_ticks``.

Fire orchestration: this system does NOT fire directly (the ShootingSystem owns validity +
flight). ``tick`` returns a list of ``FireRequest`` (ball, robot) the Sim feeds to the
ShootingSystem in order; the ShootingSystem calls back ``on_fired``/``on_dribbled`` so the
path queue and substates stay consistent.

Determinism (DESIGN §3.1) — RNG call order per control tick, robots in index order:
    * an extaking robot draws 2 uniforms per ejected ball;
    * an intaking robot draws, per *eligible* ball (in roller contact, dwelled) in ascending
      ball-id order: 1 uniform (capture roll), skipped entirely when the path has no room;
      on success 1 more (jam-at-intake roll); on FAILURE above ``bounce_min_v``, 2 more
      (eject side, eject pop);
    * end-of-transit jam rolls: 1 uniform per ball arriving at ``s = L`` this tick;
    * shove self-jam rolls: 1 uniform per shove resolved.
Eligibility/order are pure functions of state, so the draw sequence replays exactly.

Purity: mujoco + numpy + config only.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

import mujoco
import numpy as np

from pwrdrive.config.models import Config
from pwrdrive.core.fuel import FuelState, FuelSystem
from pwrdrive.core.model import (
    INTAKE_HALF_LEN,
    INTAKE_RADIUS,
    FieldData,
    intake_collider_pose,
)
from pwrdrive.core.our_intake import OurIntake


def _tick_dt() -> float:
    from pwrdrive.core.match import TICK_DT

    return TICK_DT


class PathState(enum.IntEnum):
    """Per-ball substate WITHIN a robot's flow-through path (not a wire enum — internal to
    the mechanism; the recorded FuelState stays HOPPERED for every path ball)."""

    MOVING = 0  # transiting the intestine toward the turret.
    JAMMED_INTAKE = 1  # stuck in the intake mouth.
    JAMMED_END = 2  # stuck at the intestine end.
    READY = 3  # at the end, free to leave; auto-fires now or holds under manual_fire.
    STAGED = 4  # preload held at rest in PRE_MATCH (B1) — see module doc.


_JAMMED = (PathState.JAMMED_INTAKE, PathState.JAMMED_END)


@dataclass
class FireRequest:
    """A ball ready to leave the turret this tick (the Sim hands these to the ShootingSystem
    in order). ``dribble`` is unused here (validity is decided by the shooter); the request
    just says "this front ball is ready to fire now"."""

    robot: int
    ball: int


class PathGeometry:
    """The intestine as a polyline in the robot body frame: arc length <-> body point.

    Built once per Sim from ``mechanism.path_points``. ``length`` is the queue's real
    extent; ``point_at`` maps a queue coordinate (which may be negative, for a ball still
    hanging out of the mouth) to a body-frame position, extrapolating along the first
    segment's direction below zero.
    """

    def __init__(self, points: tuple[tuple[float, float, float], ...]):
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] != 3:
            raise ValueError("mechanism.path_points must be >= 2 points of (x, y, z)")
        seg = np.diff(pts, axis=0)
        seg_len = np.linalg.norm(seg, axis=1)
        if not np.all(seg_len > 1e-9):
            raise ValueError("mechanism.path_points has a zero-length segment")
        self._pts = pts
        self._dir = seg / seg_len[:, None]
        self._cum = np.concatenate([[0.0], np.cumsum(seg_len)])
        self.length = float(self._cum[-1])

    def point_at(self, s: float) -> np.ndarray:
        """Body-frame position of a ball whose queue coordinate is ``s``."""
        if s <= 0.0:
            return self._pts[0] + self._dir[0] * s
        if s >= self.length:
            return self._pts[-1] + self._dir[-1] * (s - self.length)
        k = int(np.searchsorted(self._cum, s, side="right")) - 1
        return self._pts[k] + self._dir[k] * (s - self._cum[k])

    def tangent_at(self, s: float) -> np.ndarray:
        """Unit body-frame direction of travel at ``s`` (the feed direction)."""
        if s <= 0.0:
            return self._dir[0]
        if s >= self.length:
            return self._dir[-1]
        k = int(np.searchsorted(self._cum, s, side="right")) - 1
        return self._dir[k]

    def nearest_s(self, p: np.ndarray) -> float:
        """Queue coordinate of the point on the route closest to body-frame point ``p``.

        What a ball's arc length ALREADY IS at the moment the roller takes it. Entering it at
        a fixed ``s = 0`` instead teleports it to the mouth reference point, which for a ball
        the robot has plowed a few centimetres into the mouth is a visible jump forward
        followed by a reversal. The first segment extrapolates below zero, so a ball still
        hanging out of the mouth gets a negative coordinate rather than being snapped in."""
        best_s, best_d2 = 0.0, np.inf
        for k in range(len(self._dir)):
            a, d = self._pts[k], self._dir[k]
            seg_len = self._cum[k + 1] - self._cum[k]
            t = float((p - a) @ d)
            t = t if k == 0 else max(0.0, t)
            t = min(t, seg_len)
            off = p - (a + d * t)
            d2 = float(off @ off)
            if d2 < best_d2:
                best_d2, best_s = d2, float(self._cum[k] + t)
        return best_s


REFUSED_TICKS, REFUSED_MPS = 50, 2.0  # a ball that bounces off our intake: left alone, thrown ahead


class IntakeSystem:
    """Per-Sim intake capture + flow-through path logic over the FuelSystem. Array-oriented
    where cheap; per-ball path substate and queue coordinate are small dicts keyed by ball
    id. Called once per control tick (not per physics substep)."""

    def __init__(self, config: Config, fuel: FuelSystem, field: FieldData):
        self._config = config
        self._ic = config.intake
        self._mc = config.mechanism
        self._fuel = fuel
        self._n = config.num_robots
        self._radius = config.fuel.diameter / 2.0
        # Field interior bounds for clamping extake spawn poses (never spawn a ball
        # inside a wall).
        margin = self._radius + 0.02
        self._xlim = (margin, field.length - margin)
        self._ylim = (margin, field.width - margin)

        self._path = PathGeometry(self._mc.path_points)
        c = config.our_intake
        self.ours = {i: OurIntake(config, fuel, i) for i in range(self._n) if c.on(i)}
        self.rate = np.ones(self._n)  # the feed of a robot like ours, as a multiple of the config's
        self.refuse = np.zeros(self._n)  # share of balls that bounce off the intake of one
        self._lane = PathGeometry(c.lane_points)
        self._pitch = config.fuel.diameter  # centre-to-centre spacing of queued balls.
        self._feed_speed = self._path.length / max(self._mc.transit_time, 1e-6)
        # A ball may hang one pitch out of the mouth (it is the shover, half-ingested);
        # beyond that there is physically nowhere to put another ball.
        self._s_min = -self._pitch
        # Capture reach: centre-to-capsule-axis distance at which the roller has the ball.
        self._grab_dist = INTAKE_RADIUS + self._radius + self._ic.capture_reach
        self._box_hz = config.robot_params.robot_height / 2.0

        pool = fuel.pool_size
        # Dwell bookkeeping: ticks a ball has spent in *one specific robot's* roller reach.
        self._dwell = np.zeros(pool, dtype=np.int32)
        self._dwell_robot = np.full(pool, -1, dtype=np.int16)
        # Per-robot extake cooldown (ticks until the next ball may eject).
        self._extake_cd = np.zeros(self._n, dtype=np.int32)
        # Per-ball recapture cooldown after a dribble-eject (washing-machine fix): while
        # ``_recapture_cd[b] > 0``, robot ``_recapture_robot[b]`` may not re-intake ball b
        # (it just dribbled it out the turret; without the cooldown the still-running intake
        # would immediately recapture it in an endless loop). Ticks down every tick.
        from pwrdrive.core.match import TICK_DT

        self._recapture_ticks = max(0, int(round(self._mc.recapture_cooldown_s / TICK_DT)))
        self._recapture_cd = np.zeros(pool, dtype=np.int32)
        self._recapture_robot = np.full(pool, -1, dtype=np.int16)

        # Path substate + queue coordinate, keyed by ball id (only path balls appear).
        self._path_state: dict[int, PathState] = {}
        self._s: dict[int, float] = {}
        self._ds: dict[int, float] = {}  # metres advanced last tick (the feed velocity).
        # Per robot: the ball worth one shove — the most recently intaked one, the only one
        # the roller is still actively driving. -1 once it is spent, has left the path, or a
        # newer capture has superseded it.
        self._shover = np.full(self._n, -1, dtype=np.int32)

        # Observable feed signals (module doc). Both are per robot.
        self._shot_exit = np.zeros(self._n, dtype=bool)
        self._feed_dry = np.zeros(self._n, dtype=np.int32)

        self.flows = np.array([not config.stores_balls(i) for i in range(self._n)], dtype=bool)
        self._ran_loaded = np.zeros(self._n, dtype=bool)
        self._stopped_loaded = np.zeros(self._n, dtype=bool)

    # -- lifecycle ----------------------------------------------------------------------

    def reset(self) -> None:
        self._dwell[:] = 0
        self._dwell_robot[:] = -1
        self._extake_cd[:] = 0
        self._recapture_cd[:] = 0
        self._recapture_robot[:] = -1
        self._path_state.clear()
        self._s.clear()
        self._ds.clear()
        self._shover[:] = -1
        self._shot_exit[:] = False
        self._feed_dry[:] = 0
        self._ran_loaded[:] = self._stopped_loaded[:] = False
        for ours in self.ours.values():
            ours.reset()

    def _route(self, robot: int) -> PathGeometry:
        return self._lane if robot in self.ours else self._path

    def apply_substep(self, data: mujoco.MjData, dt: float) -> None:
        for ours in self.ours.values():
            ours.let_go(data)
        for ours in self.ours.values():
            ours.apply_substep(data, dt)

    def on_dribbled(self, robot: int, ball: int) -> None:
        """The ShootingSystem dribble-ejected ``ball`` out of ``robot``'s turret (an invalid
        auto-fire). Arm the per-ball recapture cooldown so this robot cannot immediately
        re-intake the ball it just spat out (washing-machine fix, cold-start review). The ball
        is now loose fuel; other robots may intake it right away. Called before the ball leaves
        the path queue (``on_fired`` also fires for the same ball to drop the bookkeeping)."""
        if self._recapture_ticks > 0:
            self._recapture_cd[ball] = self._recapture_ticks
            self._recapture_robot[ball] = robot

    def seed_preload(self, robot: int, balls: list[int], tick: int) -> None:
        """Register preloaded path balls (staged HOPPERED by FuelSystem.reset) as STAGED:
        held at rest in the path with no transit (B1 fix, cold-start review).

        A preload must not self-fire in PRE_MATCH. The old behavior started preloads MOVING
        at reset, so their transit completed and they AUTO-FIRED during PRE_MATCH (scoring
        nothing under the B2 gate) — the AUTO volley never happened under the AUTO banner and
        every session/R-reset started with an empty path. STAGED balls do not advance until
        ``release_staged`` is called (at match start), or until the driver actively runs the
        intake in PRE_MATCH practice (``unstage_all`` — practice is practice).

        They stage queued at the MOUTH end, back ball in the mouth, because that is where
        loading through the intake leaves them: there is no ball sensor telling the feed to
        keep running once the last one is in. So the front preload still has most of the
        intestine to cover, and the AUTO volley opens a fraction of a transit in. ``tick`` is
        unused (kept for call-site stability)."""
        n = len(balls)
        for k, b in enumerate(balls):
            self._path_state[b] = PathState.STAGED
            self._s[b] = min(self._route(robot).length, (n - 1) * self._pitch) - k * self._pitch

    def release_staged(self, tick: int) -> None:
        """Begin transit for every STAGED preload ball (call at MATCH START — the AUTO volley
        begins here, B1)."""
        for b, st in self._path_state.items():
            if st is PathState.STAGED:
                self._path_state[b] = PathState.MOVING

    def unstage_all(self, tick: int) -> None:
        """Un-stage every STAGED ball into normal transit (call when the driver runs the
        intake during PRE_MATCH practice — practice is practice, B1). Same effect as
        ``release_staged`` but named for the practice-drive trigger; idempotent once nothing
        is STAGED."""
        self.release_staged(tick)

    def has_staged(self) -> bool:
        """True while any preload is still STAGED (PRE_MATCH, not yet released/un-staged)."""
        return any(st is PathState.STAGED for st in self._path_state.values())

    # -- introspection (HUD / State / tests) --------------------------------------------

    def path_state(self, ball: int) -> PathState | None:
        return self._path_state.get(ball)

    def path_s(self, ball: int) -> float | None:
        """Queue coordinate of a held ball, in metres along the intestine from the mouth."""
        return self._s.get(ball)

    @property
    def path_length(self) -> float:
        return self._path.length

    def jammed_count(self, robot: int) -> int:
        """Number of jammed balls currently in this robot's path (HUD / State / tests)."""
        return sum(1 for b in self._fuel.hoppers[robot] if self._path_state.get(b) in _JAMMED)

    def jammed_counts(self) -> np.ndarray:
        """(N,) jammed-ball count per robot. PRIVILEGED — the real robot has no sensor that
        can report this (module doc); it is for reward shaping and diagnostics, not for a
        policy that has to run on hardware."""
        return np.array([self.jammed_count(i) for i in range(self._n)], dtype=np.uint8)

    def shot_exits(self) -> np.ndarray:
        """(N,) a ball left the turret this tick. OBSERVABLE — flywheel velocity dip."""
        return self._shot_exit

    def feed_dry_ticks(self) -> np.ndarray:
        """(N,) control ticks the roller has run deployed with nothing leaving the turret.
        OBSERVABLE — wrist encoder + own roller command + flywheel dips."""
        return self._feed_dry

    def path_occupancy(self, robot: int) -> list[PathState]:
        """Front-to-back list of the PathState of each ball in this robot's path (HUD dots).
        Empty when the path is empty. A ball with no recorded substate (edge case) reports
        MOVING."""
        return [self._path_state.get(b, PathState.MOVING) for b in self._fuel.hoppers[robot]]

    # -- the tick driver ----------------------------------------------------------------

    def approach_rates(self, v_app: float, v_lat: float = 0.0) -> tuple[float, float]:
        """(capture_rate, jam_intake_rate) for a chassis velocity, decomposed into the
        component along the intake's +x (``v_app``, signed) and across it (``v_lat``).

        The sweet spot Adam described: full capture up to ``capture_v_good``, decaying above
        it as the roller runs out of time to accelerate the ball; a cosine lobe on the
        approach angle, because a strafe sweeps the ball along the roller bar rather than
        into it (and backing away captures nothing); and a jam penalty that grows as the
        speed falls to zero, because nothing is driving the ball through the intestine.
        """
        ic = self._ic
        speed = float(np.hypot(v_app, v_lat))
        if speed <= ic.capture_v_good:
            rate = ic.capture_rate
        else:
            k = (speed - ic.capture_v_good) / max(ic.capture_v_falloff, 1e-6)
            rate = ic.capture_rate / (1.0 + k * k)
        rate = max(rate, ic.capture_rate_min)
        if speed > ic.capture_angle_min_v:
            rate *= max(0.0, v_app / speed) ** ic.capture_angle_power

        slow = max(0.0, 1.0 - speed / max(ic.jam_slow_v, 1e-6))
        jam = min(0.95, self._mc.jam_intake_rate + ic.jam_slow_extra * slow)
        return rate, jam

    def roller_segment(self, wrist_u: float) -> tuple[np.ndarray, np.ndarray]:
        """(a, b) endpoints of the intake roller capsule's axis in the robot body frame, at
        wrist angle ``wrist_u``. This is the same geometry ``sim._update_intake_collider``
        writes into mjModel, so capture and collision agree by construction."""
        pos, quat = intake_collider_pose(float(wrist_u), self._box_hz)
        w, x, y, z = quat
        # Capsule's own +Z is its axis; third column of R(quat).
        axis = np.array(
            [2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)]
        )
        c = np.asarray(pos)
        return c - axis * INTAKE_HALF_LEN, c + axis * INTAKE_HALF_LEN

    def tick(
        self,
        data: mujoco.MjData,
        tick: int,
        robot_pose: np.ndarray,  # (N, 4): x, y, z, yaw
        intake_active: np.ndarray,  # (N,) bool
        extake: np.ndarray,  # (N,) bool
        enabled: np.ndarray,  # (N,) bool — a disabled robot's mechanism halts (no advance/fire)
        rng: np.random.Generator,
        robot_vel: np.ndarray | None = None,  # (N, 2) world vx, vy
        wrist_u: np.ndarray | None = None,  # (N,) live wrist angle, rotations
    ) -> list[FireRequest]:
        """Advance capture + flow-through by one control tick (see module doc for RNG order).

        Returns the ordered list of ``FireRequest``: front balls at the end of the path with
        nothing in the way, ready to fire this tick. The Sim feeds these to the
        ShootingSystem, which calls back ``on_fired`` / ``on_dribbled``."""
        ic = self._ic
        fuel = self._fuel

        # Observable feed signals. The exit flag is set by ``on_fired``, which the
        # ShootingSystem calls back LATER this same tick, so clearing it here leaves it
        # readable for the whole window between this tick's shooting and the next one's.
        self._shot_exit[:] = False
        self._feed_dry[intake_active] += 1
        self._feed_dry[~intake_active] = 0

        # Cooldowns tick down regardless of flags.
        np.maximum(self._extake_cd - 1, 0, out=self._extake_cd)
        np.maximum(self._recapture_cd - 1, 0, out=self._recapture_cd)
        # Clear the recapture owner once a ball's cooldown has fully elapsed (so it doesn't
        # linger and block a legitimate later intake by the same robot).
        self._recapture_robot[self._recapture_cd == 0] = -1

        in_play = fuel.state == FuelState.IN_PLAY
        pos = fuel.positions(data)  # (P, 3) view

        # Track which balls are in SOME active roller's reach this tick (for dwell decay).
        in_any_reach = np.zeros(fuel.pool_size, dtype=bool)

        # -- 1) capture / extake (per robot, index order) ---------------------------------
        back = extake & enabled
        for i, ours in self.ours.items():
            u = 0.0 if wrist_u is None else float(wrist_u[i])
            ours.command(data, -1.0 if back[i] else float(intake_active[i]), u)
        for i in range(self._n):
            if i in self.ours:
                self._our_tick(data, i, bool(intake_active[i]), bool(back[i]), rng)
                continue
            rx, ry, rz, yaw = robot_pose[i]

            if extake[i]:
                # Extake = Unclog: the reversed feed pushes the column back out the mouth.
                if self._extake_cd[i] == 0 and fuel.hoppers[i]:
                    self._eject_mouth_ball(data, i, rx, ry, yaw, rng)
                    self._extake_cd[i] = ic.extake_interval_ticks
                continue

            if not intake_active[i]:
                continue

            # Ball positions in the robot frame (yaw-only; z relative to body center).
            c, s = np.cos(-yaw), np.sin(-yaw)
            dx = pos[:, 0] - rx
            dy = pos[:, 1] - ry
            lx = c * dx - s * dy
            ly = s * dx + c * dy
            lz = pos[:, 2] - rz
            local = np.stack((lx, ly, lz), axis=1)
            a, b = self.roller_segment(0.0 if wrist_u is None else wrist_u[i])
            inside = in_play & (_dist_to_segment(local, a, b) <= self._grab_dist)
            # Washing-machine fix: a ball this robot just dribbled is invisible to this
            # robot's intake until its recapture cooldown elapses (it is still loose fuel to
            # everyone else). Excluding it means no dwell, no capture roll, and no RNG draw
            # for it — so the deterministic draw sequence is exactly as if the ball had
            # already drifted clear of the mouth.
            inside &= ~((self._recapture_cd > 0) & (self._recapture_robot == i))
            in_any_reach |= inside

            ids = np.flatnonzero(inside)
            for ball in ids:
                if self._dwell_robot[ball] in (-1, i):
                    self._dwell_robot[ball] = i
                    self._dwell[ball] += 1

            # Chassis velocity decomposed in the intake frame. Ball velocity is not
            # subtracted: loose fuel is near-stationary on carpet, and using the robot's own
            # motion keeps this a property the driver/policy controls.
            v_app = v_lat = 0.0
            if robot_vel is not None:
                fx, fy = np.cos(yaw), np.sin(yaw)
                v_app = float(robot_vel[i, 0] * fx + robot_vel[i, 1] * fy)
                v_lat = float(-robot_vel[i, 0] * fy + robot_vel[i, 1] * fx)
            cap_rate, jam_rate = self.approach_rates(v_app, v_lat)

            # Capture rolls: eligible = dwelled in this robot's reach; ascending ball id.
            # A path with no room takes NO capture roll, but the ball is still against a
            # spinning roller and the robot is still driving at it — so above the band it
            # still gets squeezed out the side. It used to just break out of the loop, which
            # left a full robot silently bulldozing a ball around the field for as long as it
            # kept driving.
            for ball in ids:
                room = self._has_room(i)
                if self._dwell_robot[ball] != i or self._dwell[ball] < ic.dwell_ticks:
                    continue
                if room and rng.random() < cap_rate:
                    self._capture_into_path(
                        data, int(ball), i, tick, rng, jam_rate, local[ball]
                    )
                    self._dwell[ball] = 0
                    self._dwell_robot[ball] = -1
                elif abs(v_app) >= ic.bounce_min_v:
                    self._bounce_off(
                        data, int(ball), i, yaw, v_app, rng, float(local[ball, 1])
                    )
                    self._dwell[ball] = 0
                    self._dwell_robot[ball] = -1

        # Balls no longer in any active reach lose their dwell.
        stale = ~in_any_reach & (self._dwell_robot >= 0)
        self._dwell[stale] = 0
        self._dwell_robot[stale] = -1

        # -- 2) resolve shoves, then advance the serial queue -----------------------------
        # A disabled robot's mechanism halts entirely (no advance / jam rolls / fire).
        for i in range(self._n):
            if self.flows[i]:
                self._note_stop(i, bool(enabled[i]), rng)
            if not enabled[i]:
                continue
            self._resolve_shove(i, rng)
            if i not in self.ours:
                self._advance_queue(i, rng)
            elif not extake[i]:
                self._advance_lane(i, rng)

        # -- 3) collect fire requests (front ball at the end, unjammed) -------------------
        return self._collect_fire_requests(tick, enabled)

    def _note_stop(self, robot: int, enabled: bool, rng: np.random.Generator) -> None:
        """Balls left inside by a forced stop may clog the next start: 1 uniform draw then."""
        path = self._fuel.hoppers[robot]
        if not enabled:
            self._stopped_loaded[robot] |= self._ran_loaded[robot]
            self._ran_loaded[robot] = False
            return
        if self._stopped_loaded[robot] and path:
            if rng.random() < self._mc.restart_clog_rate:
                self._path_state[path[0]] = PathState.JAMMED_END
                self._shover[robot] = -1
        self._stopped_loaded[robot] = False
        self._ran_loaded[robot] = any(self._path_state.get(b) is not PathState.STAGED for b in path)

    # -- our robot's intake (our_intake.py) ----------------------------------------------

    def _our_tick(
        self, data: mujoco.MjData, i: int, active: bool, extake: bool, rng
    ) -> None:
        """Hand the balls the roller holds at the throat to the lane, or run both backwards. RNG:
        1 uniform per ball taken in, 2 per ball let out, 1 more per ball where some are refused."""
        ours = self.ours[i]
        c = ours.c
        if extake:
            self._reverse_lane(data, i, rng)
            return
        if not active or ours.speed < 0.25 * c.surface_speed:
            return
        mouth = ours.mouth(data)
        held = np.flatnonzero(mouth.gripped)
        for k in held[np.argsort(np.abs(mouth.pos[held, 1]), kind="stable")]:
            ball = int(mouth.ids[k])
            if (self._recapture_cd[ball] > 0 and self._recapture_robot[ball] == i) or not (
                self._lane_has_room(i)
            ):
                continue
            if self.refuse[i] > 0.0 and rng.random() < self.refuse[i]:
                self._recapture_cd[ball], self._recapture_robot[ball] = REFUSED_TICKS, i
                _, rot = ours.frame(data)
                v = self._fuel.dof_slice(ball).start
                body = data.qvel[ours._v : ours._v + 2]
                data.qvel[v : v + 2] = body + REFUSED_MPS * rot[:2, 0]
                continue
            s = max(self._lane.nearest_s(mouth.pos[k]), 0.0)
            path = self._fuel.hoppers[i]
            if path:
                s = min(s, self._s[path[-1]] - self._pitch)
            self._fuel.capture(data, ball, i)
            self._s[ball] = s
            ours.offset[ball] = mouth.pos[k] - self._lane.point_at(s)
            stuck = rng.random() < (c.jam_rate_abreast if len(held) > 1 else c.jam_rate)
            self._path_state[ball] = PathState.JAMMED_INTAKE if stuck else PathState.MOVING
            self._shover[i] = ball

    def _lane_has_room(self, robot: int) -> bool:
        path = self._fuel.hoppers[robot]
        cap = self._config.path_limit(robot) + bool(self.jammed_count(robot))
        return len(path) < cap and (not path or self._s[path[-1]] >= self._pitch)

    def _advance_lane(self, robot: int, rng: np.random.Generator) -> None:
        """`_advance_queue` for our lane: quick up to the last ball length, the measured feed over
        that. RNG: 1 uniform per jammed ball, 1 per ball that arrives at the turret."""
        c, dt = self._config.our_intake, _tick_dt()
        length = limit = self._lane.length
        feed = self._feed_speed if c.turret_feed is None else c.turret_feed
        feed *= self.rate[robot]
        for b in self._fuel.hoppers[robot]:
            st, s = self._path_state.get(b, PathState.MOVING), self._s[b]
            if st in _JAMMED and rng.random() < dt / c.jam_clear_s:
                st = self._path_state[b] = PathState.MOVING
            v = feed if s >= length - self._pitch else c.lane_speed
            new = s if st is PathState.STAGED or st in _JAMMED else max(s, min(s + v * dt, limit))
            self._s[b], self._ds[b] = new, new - s
            if st is PathState.MOVING and new >= length - 1e-9:
                stuck = s < length - 1e-9 and rng.random() < c.jam_end_rate
                self._path_state[b] = PathState.JAMMED_END if stuck else PathState.READY
            limit = new - self._pitch

    def _reverse_lane(self, data: mujoco.MjData, i: int, rng: np.random.Generator) -> None:
        """The whole column backs out at lane speed, which also frees what was stuck. The ball at
        the mouth leaves once nothing lies in its place."""
        ours = self.ours[i]
        step = ours.c.lane_speed * _tick_dt()
        path = self._fuel.hoppers[i]
        if not path:
            return
        back = min(step, self._s[path[-1]])
        for b in path:
            self._s[b] -= back
            self._ds[b] = -back
            self._path_state[b] = PathState.MOVING
        ball = path[-1]
        if self._s[ball] > 1e-9:
            return
        p0, rot = ours.frame(data)
        at = p0 + rot @ (self._lane.point_at(0.0) + ours.offset.get(ball, 0.0))
        loose = self._fuel.positions(data)[self._fuel.state == FuelState.IN_PLAY]
        if len(loose) and np.linalg.norm(loose - at, axis=1).min() < 0.95 * self._pitch:
            return
        ic = self._ic
        v = np.array((ic.extake_speed + rng.uniform(-ic.extake_jitter, ic.extake_jitter),
                      rng.uniform(-ic.extake_jitter, ic.extake_jitter), 0.0))  # fmt: skip
        self._fuel.extake_back(data, i, at, data.qvel[ours._v : ours._v + 3] + rot @ v)
        for held in (self._path_state, self._s, self._ds, ours.offset):
            held.pop(ball, None)
        if self._shover[i] == ball:
            self._shover[i] = -1

    # -- capture into the flow-through path --------------------------------------------

    def _has_room(self, robot: int) -> bool:
        """Is there physically anywhere to put another ball?

        ``path_capacity`` is the steady-state flow occupancy — how many balls are in transit
        at once when the mechanism is working, which is small because there is no hopper. A
        JAM breaks that assumption: balls pile up against the blockage, and the real limit
        becomes the intestine's own length. Adam's ground truth is unconditional — "nothing
        intaking another ball doesn't fix" — so a jammed path always has room for the one
        ball that would shove it. One extra slot, because past that the queue has backed out
        of the mouth and extake (the real Unclog) is the only way out.
        """
        path = self._fuel.hoppers[robot]
        cap = self._config.path_limit(robot) + (1 if self.jammed_count(robot) else 0)
        if len(path) >= cap:
            return False
        return not path or self._s[path[-1]] - self._pitch >= self._s_min - 1e-9

    def _bounce_off(
        self,
        data: mujoco.MjData,
        ball: int,
        robot: int,
        yaw: float,
        v_app: float,
        rng: np.random.Generator,
        lateral_offset: float = 0.0,
    ) -> None:
        """The roller overran the ball: it is squeezed OUT OF THE MOUTH (2 uniform draws).

        The ball is directly in front of a robot that is still driving forward, so it cannot
        leave backwards — reversing it only parks it against the bumper, where the robot
        catches up within a tick and plows it along for the whole refractory. What it can do
        is ride up the face of the roller and out past the end of the bar, which is what
        overrunning an over-the-bumper intake actually looks like. So the eject keeps most of
        the chassis' forward speed (the ball is not going to end up under the robot), takes a
        lateral component with a FLOOR toward one side, and pops up off the roller.
        """
        ic = self._ic
        c, s = np.cos(yaw), np.sin(yaw)
        fwd = abs(v_app) * (1.0 - ic.bounce_restitution)
        mag = rng.uniform(-1.0, 1.0)
        # Which END of the bar the ball goes out is set by which end it is already nearer,
        # not by a fresh coin every eject: a ball that has started sliding one way keeps
        # going. Re-drawing the side sent successive ejects in opposite directions and the
        # ball just rattled around the middle of the mouth until the roller happened to take
        # it. Only a ball still on the centreline gets its side from the draw.
        side = np.sign(lateral_offset) if abs(lateral_offset) > 0.02 else np.sign(mag) or 1.0
        lat = side * (ic.bounce_lateral_min + ic.bounce_lateral * abs(mag))
        pop = ic.bounce_pop * rng.uniform(0.5, 1.0)
        vel = np.array([c * fwd - s * lat, s * fwd + c * lat, pop])
        # Written straight to qvel: the ball never leaves IN_PLAY on a bounce, so there is
        # no FuelSystem transition to make.
        dof = self._fuel.dof_slice(ball)
        data.qvel[dof.start : dof.start + 3] = vel
        ticks = max(1, int(round(ic.bounce_cooldown_s / _tick_dt())))
        self._recapture_cd[ball] = ticks
        self._recapture_robot[ball] = robot

    def _capture_into_path(
        self,
        data: mujoco.MjData,
        ball: int,
        robot: int,
        tick: int,
        rng: np.random.Generator,
        jam_rate: float | None = None,
        local: np.ndarray | None = None,
    ) -> None:
        """IN_PLAY -> HOPPERED: the ball joins the BACK of the serial queue AT THE ARC LENGTH
        IT IS ALREADY AT (``local`` is its body-frame position), backed off to a pitch behind
        whatever is already queued. It may JAM in the mouth on a seeded roll; either way it is
        marked a SHOVER, so if there is a jam ahead of it, closing up against that jam will
        clear it.

        Entering at a fixed ``s = 0`` teleported the ball to the mouth reference point. The
        roller reaches ~8 cm past that point, so a ball being plowed into the mouth jumped
        FORWARD at the instant of capture and then reversed — the one frame in the transit
        where the ball visibly does something no ball does."""
        fuel = self._fuel
        path = fuel.hoppers[robot]
        s_enter = 0.0 if local is None else self._path.nearest_s(np.asarray(local, float))
        if path:
            s_enter = min(s_enter, self._s[path[-1]] - self._pitch)
        s_enter = max(s_enter, self._s_min)
        fuel.capture(data, ball, robot)  # appends to the back of the queue.
        self._s[ball] = s_enter
        jr = self._mc.jam_intake_rate if jam_rate is None else jam_rate
        self._path_state[ball] = (
            PathState.JAMMED_INTAKE if rng.random() < jr else PathState.MOVING
        )
        self._shover[robot] = ball

    # -- queue advance / jam / shove ----------------------------------------------------

    def _resolve_shove(self, robot: int, rng: np.random.Generator) -> None:
        """Adam's ground truth, and the ONLY thing that clears a jam short of extake: a ball
        intaked after the jam formed, driven up against the jammed chain, shoves the whole
        chain ahead of it through at once — and may get stuck itself doing it.

        The shover must be in CONTACT: every gap from it forward to the jam within one pitch.
        Freshly intaked balls at the back of a long path therefore have to transit up to the
        blockage first, which is why a shove is not instant."""
        shover = int(self._shover[robot])
        path = self._fuel.hoppers[robot]
        if shover < 0 or shover not in path:
            return
        k = path.index(shover)
        # Walk forward from the shover for as long as the chain stays in contact.
        jam_end = -1
        for j in range(k - 1, -1, -1):
            if self._s[path[j]] - self._s[path[j + 1]] > self._pitch + 1e-6:
                break
            if self._path_state.get(path[j]) in _JAMMED:
                jam_end = j
        if jam_end < 0:
            return
        for j in range(jam_end, k):
            if self._path_state.get(path[j]) in _JAMMED:
                self._path_state[path[j]] = PathState.MOVING
        self._shover[robot] = -1
        if rng.random() < self._mc.jam_shover_rate:
            self._path_state[shover] = PathState.JAMMED_END

    def _advance_queue(self, robot: int, rng: np.random.Generator) -> None:
        """Move the queue one control tick, front to back. Each ball advances at the feed
        speed until it reaches the path end or comes within one pitch of the ball ahead;
        a jammed ball does not move at all and everything behind it stacks up.

        A ball that ARRIVES at the end rolls ``jam_end_rate``: JAMMED_END (stuck at the
        intestine end) or READY (auto-fires)."""
        path = self._fuel.hoppers[robot]
        if not path:
            return
        step = self._feed_speed * _tick_dt()
        limit = self._path.length
        for b in path:
            st = self._path_state.get(b, PathState.MOVING)
            if st is PathState.STAGED or st in _JAMMED:
                self._ds[b] = 0.0
                limit = self._s[b] - self._pitch
                continue
            s_new = max(self._s[b], min(self._s[b] + step, limit))
            self._ds[b] = s_new - self._s[b]
            self._s[b] = s_new
            if st is PathState.MOVING and s_new >= self._path.length - 1e-9:
                jammed = rng.random() < self._mc.jam_end_rate
                self._path_state[b] = PathState.JAMMED_END if jammed else PathState.READY
            limit = self._s[b] - self._pitch

    def _collect_fire_requests(self, tick: int, enabled: np.ndarray) -> list[FireRequest]:
        """The front ball fires when it is READY at the path end. A disabled robot produces
        no fire request (its mechanism is halted). With manual_fire the ready ball HOLDS
        instead — the Sim gates on ``Controls.shoot``; here we just report it."""
        out: list[FireRequest] = []
        for i in range(self._n):
            if not enabled[i]:
                continue
            path = self._fuel.hoppers[i]
            if path and self._path_state.get(path[0]) is PathState.READY:
                out.append(FireRequest(robot=i, ball=path[0]))
        return out

    # -- kinematic placement -------------------------------------------------------------

    def place_carried(
        self, data: mujoco.MjData, robot_pose: np.ndarray, robot_vel: np.ndarray
    ) -> None:
        """Write every held ball's world pose from its queue coordinate (call once per
        control tick, AFTER the physics substeps, so the balls land on the pose the robot
        actually ended the tick at).

        The ball keeps the contact-free, gravity-compensated treatment ``fuel._park_ball``
        gave it, so it is out of broadphase and costs the solver nothing — it is simply
        somewhere real instead of in an off-field slot. ``qvel`` carries the prescribed feed
        velocity (chassis velocity plus the feed tangent) rather than a finite difference, so
        the recorded fuel velocity is honest and a capture teleport cannot show up as a
        thousand-metre-per-second spike. A ball stacked up behind a jam reports the chassis
        velocity alone, because that is all it has. Chassis spin is not folded in; over a
        0.62 m path at realistic yaw rates it is centimetres per second."""
        inv_dt = 1.0 / _tick_dt()
        placed = False
        for i in range(self._n):
            path = self._fuel.hoppers[i]
            if not path:
                continue
            placed = True
            if i in self.ours:
                self._place_in_lane(data, i, robot_vel[i])
                continue
            yaw = robot_pose[i, 3]
            c, s = np.cos(yaw), np.sin(yaw)
            for b in path:
                local = self._path.point_at(self._s[b])
                q = self._fuel.qpos_slice(b)
                data.qpos[q.start] = robot_pose[i, 0] + c * local[0] - s * local[1]
                data.qpos[q.start + 1] = robot_pose[i, 1] + s * local[0] + c * local[1]
                data.qpos[q.start + 2] = robot_pose[i, 2] + local[2]
                t = self._path.tangent_at(self._s[b]) * (self._ds.get(b, 0.0) * inv_dt)
                d = self._fuel.dof_slice(b)
                data.qvel[d.start] = robot_vel[i, 0] + c * t[0] - s * t[1]
                data.qvel[d.start + 1] = robot_vel[i, 1] + s * t[0] + c * t[1]
                data.qvel[d.start + 2] = t[2]
        if placed:
            # Realize the writes into geom_xpos so a renderer reading this MjData draws the
            # ball where it now is. Forward KINEMATICS only -- 6 us against mj_forward's 781
            # on the 504-ball scene, and no renderer needs the constraint solve.
            mujoco.mj_kinematics(self._fuel.model, data)

    def _place_in_lane(self, data: mujoco.MjData, robot: int, base_vel: np.ndarray) -> None:
        ours, dt = self.ours[robot], _tick_dt()
        p0, rot = ours.frame(data)
        for b in self._fuel.hoppers[robot]:
            off = ours.offset.get(b)
            shift = np.zeros(3)
            if off is not None:
                far = float(np.linalg.norm(off))
                left = off * max(1.0 - ours.c.shift_speed * dt / max(far, 1e-9), 0.0)
                shift = left - off
                ours.offset[b] = left
                if far <= ours.c.shift_speed * dt:
                    del ours.offset[b]
            q, d = self._fuel.qpos_slice(b), self._fuel.dof_slice(b)
            at = self._lane.point_at(self._s[b]) + (0.0 if off is None else off + shift)
            data.qpos[q.start : q.start + 3] = p0 + rot @ at
            v = rot @ (self._lane.tangent_at(self._s[b]) * self._ds.get(b, 0.0) + shift) / dt
            v[:2] += base_vel
            data.qvel[d.start : d.start + 3] = v

    # -- callbacks from the ShootingSystem (fire outcome) -------------------------------

    def on_fired(self, robot: int, ball: int) -> None:
        """The ShootingSystem consumed the front ball (valid flight OR invalid dribble). Drop
        it from the path bookkeeping; the FuelSystem already popped the queue. Either way the
        ball physically went through the flywheel, which is the one per-ball event the real
        robot can detect (module doc)."""
        self._path_state.pop(ball, None)
        self._s.pop(ball, None)
        self._ds.pop(ball, None)
        if robot in self.ours:
            self.ours[robot].offset.pop(ball, None)
        if self._shover[robot] == ball:
            self._shover[robot] = -1
        self._shot_exit[robot] = True
        self._feed_dry[robot] = 0

    # -- extake (Unclog) ----------------------------------------------------------------

    def _eject_mouth_ball(
        self,
        data: mujoco.MjData,
        robot: int,
        rx: float,
        ry: float,
        yaw: float,
        rng: np.random.Generator,
    ) -> None:
        """Reverse-eject the ball nearest the MOUTH out the intake (the real Unclog), with
        seeded velocity (2 uniform draws: forward-speed jitter, lateral jitter).

        Which ball leaves is decided by which way the feed runs, not by which end of the
        queue is more interesting: reversing the roller and the index drives the column back
        toward the intake, so the ball at the mouth is the one that comes out. Ejecting the
        muzzle-end ball instead teleported it the full length of the intestine."""
        ic = self._ic
        c, s = np.cos(yaw), np.sin(yaw)
        ex = ic.capture_center[0]
        px = rx + c * ex
        py = ry + s * ex
        px = float(np.clip(px, *self._xlim))
        py = float(np.clip(py, *self._ylim))
        pos = np.array([px, py, self._radius + 0.002])

        v_fwd = ic.extake_speed + rng.uniform(-ic.extake_jitter, ic.extake_jitter)
        v_lat = rng.uniform(-ic.extake_jitter, ic.extake_jitter)
        vel = np.array([c * v_fwd - s * v_lat, s * v_fwd + c * v_lat, 0.0])
        ball = self._fuel.extake_back(data, robot, pos, vel)
        self._path_state.pop(ball, None)
        self._s.pop(ball, None)
        self._ds.pop(ball, None)
        if self._shover[robot] == ball:
            self._shover[robot] = -1


def _dist_to_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(P,) distance from each point in ``p`` (P, 3) to the segment ``a``-``b``."""
    ab = b - a
    denom = float(ab @ ab)
    t = np.clip(((p - a) @ ab) / denom, 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)
