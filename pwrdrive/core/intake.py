"""Physical intake capture + flow-through path ("intestine") — the REAL FRC 4765 mechanism
(DESIGN §3.6, mechanism rebuild; robot_code.md §8).

Adam's ground truth (verbatim): "when intake is down, it intakes then immediately shoots,
there is no separate control for that, we don't have a hopper. if you intake, it goes
through the intestine and then immediately shoots. sometimes balls either get stuck in the
intake or at the end of the intestine, but nothing intaking another ball doesn't fix (the
ball shoves both balls through, although sometimes the shovy ball then gets stuck itself)."

The model
--------
Capture is SPEED-DEPENDENT (Adam, on hardware feel): full rate up to ``capture_v_good``,
decaying above it because the roller cannot accelerate the ball before it is overrun, and
an added jam-at-intake penalty as approach speed falls toward zero because nothing drives
the ball through. A failed capture above ``bounce_min_v`` EJECTS the ball with a short
refractory — otherwise it just sits in the mouth and re-rolls, making capture effectively
certain (88% within 5 ticks) and "bouncing off" impossible.

A ball dwelling in the mouth box while the intake is
deployed passes a seeded capture roll and enters the robot's FLOW-THROUGH PATH
(``fuel.capture`` -> FuelState.HOPPERED, which now means "in the robot's path", not "in a
hopper"). The path is a small FIFO (``mechanism.path_capacity``), ordered FRONT (nearest the
turret) to BACK (the intake mouth).

Each ball in the path carries a PATH SUBSTATE:

    MOVING          transiting the intestine; ``ready_tick`` is when it reaches the end.
    JAMMED_INTAKE   stuck in the intake mouth (seeded roll at capture).
    JAMMED_END      stuck at the intestine end (seeded roll at end-of-transit).
    READY           reached the end, front is clear, waiting to auto-fire (manual_fire) or
                    fired this same tick (auto-fire); a transient bookkeeping state.

Auto-fire: when the FRONT ball reaches its ``ready_tick`` and nothing ahead of it is jammed,
it AUTO-FIRES out the turret (no shoot button — Adam's "immediately shoots"). Firing legality
(own zone + LOS + range) is evaluated by the ShootingSystem at fire time; a valid shot flies
to the hub, an invalid one dribble-ejects low+slow (``mechanism.eject_invalid``). With
``shooting.manual_fire`` the ready ball instead HOLDS at the path end until ``Controls.shoot``.

Jams: a jammed ball blocks the path (nothing ahead of it can advance or fire). Intaking
ANOTHER ball SHOVES all jammed balls through in quick succession — they fire in order, one
per ``shove_interval_ticks``, with a seeded ``jam_shover_rate`` chance the shoving ball then
jams itself (so the shove doesn't always fully clear the path).

Extake (X) is the real ``Unclog`` (robot_code.md §8): while held, it reverse-ejects the
FRONTMOST ball(s) out the intake, one per ``extake_interval_ticks``.

Fire orchestration: this system does NOT fire directly (the ShootingSystem owns validity +
flight). ``tick`` returns a list of ``FireRequest`` (ball, robot) the Sim feeds to the
ShootingSystem in order; the ShootingSystem calls back ``on_fired``/``on_dribbled`` so the
path FIFO and substates stay consistent.

Determinism (DESIGN §3.1) — RNG call order per control tick, robots in index order:
    * an extaking robot draws 2 uniforms per ejected ball;
    * an intaking robot draws, per *eligible* ball (dwelled, path not full) in ascending
      ball-id order: 1 uniform (capture roll); on success 1 more (jam-at-intake roll); on
      FAILURE above ``bounce_min_v``, 2 more (bounce lateral + spin);
    * end-of-transit jam rolls: 1 uniform per ball reaching the end this tick, in path
      (front-to-back) order, robots in index order;
    * shove self-jam rolls: 1 uniform per shoved ball, in fire order.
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
from pwrdrive.core.model import FieldData


def _tick_dt() -> float:
    from pwrdrive.core.match import TICK_DT

    return TICK_DT


class PathState(enum.IntEnum):
    """Per-ball substate WITHIN a robot's flow-through path (not a wire enum — internal to
    the mechanism; the recorded FuelState stays HOPPERED for every path ball)."""

    MOVING = 0  # transiting the intestine toward the turret.
    JAMMED_INTAKE = 1  # stuck in the intake mouth.
    JAMMED_END = 2  # stuck at the intestine end.
    READY = 3  # reached the end, front clear, awaiting auto-fire / manual trigger.
    STAGED = 4  # preload held at rest in PRE_MATCH — transit does not start until match
    #             start (or until the driver runs the intake in practice, which un-stages
    #             everything). Prevents preloads self-firing before the AUTO volley (B1).


@dataclass
class FireRequest:
    """A ball ready to leave the turret this tick (the Sim hands these to the ShootingSystem
    in order). ``dribble`` is unused here (validity is decided by the shooter); the request
    just says "this front ball is ready to fire now"."""

    robot: int
    ball: int


class IntakeSystem:
    """Per-Sim intake capture + flow-through path logic over the FuelSystem. Array-oriented
    where cheap; per-ball path substate is a small dict keyed by ball id. Called once per
    control tick (not per physics substep)."""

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

        pool = fuel.pool_size
        # Dwell bookkeeping: ticks a ball has spent in *one specific robot's* box.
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

        # Path substate + transit timers, keyed by ball id (only path balls appear).
        self._path_state: dict[int, PathState] = {}
        self._ready_tick: dict[int, int] = {}
        # Per-robot shove cooldown (ticks between successive shove-through auto-fires).
        self._shove_cd = np.zeros(self._n, dtype=np.int32)

    # -- lifecycle ----------------------------------------------------------------------

    def reset(self) -> None:
        self._dwell[:] = 0
        self._dwell_robot[:] = -1
        self._extake_cd[:] = 0
        self._shove_cd[:] = 0
        self._recapture_cd[:] = 0
        self._recapture_robot[:] = -1
        self._path_state.clear()
        self._ready_tick.clear()

    def on_dribbled(self, robot: int, ball: int) -> None:
        """The ShootingSystem dribble-ejected ``ball`` out of ``robot``'s turret (an invalid
        auto-fire). Arm the per-ball recapture cooldown so this robot cannot immediately
        re-intake the ball it just spat out (washing-machine fix, cold-start review). The ball
        is now loose fuel; other robots may intake it right away. Called before the ball leaves
        the path FIFO (``on_fired`` also fires for the same ball to drop the path bookkeeping)."""
        if self._recapture_ticks > 0:
            self._recapture_cd[ball] = self._recapture_ticks
            self._recapture_robot[ball] = robot

    def seed_preload(self, robot: int, balls: list[int], tick: int) -> None:
        """Register preloaded path balls (staged HOPPERED by FuelSystem.reset) as STAGED:
        held at rest in the path with NO transit deadline (B1 fix, cold-start review).

        A preload must not self-fire in PRE_MATCH. The old behavior started preloads MOVING
        at reset, so their transit completed and they AUTO-FIRED during PRE_MATCH (scoring
        nothing under the B2 gate) — the AUTO volley never happened under the AUTO banner and
        every session/R-reset started with an empty path. STAGED balls do not transit until
        ``release_staged`` is called (at match start), or until the driver actively runs the
        intake in PRE_MATCH practice (``unstage_all`` — practice is practice). ``tick`` is
        unused now (kept for call-site stability); the transit deadline is set at release."""
        for b in balls:
            self._path_state[b] = PathState.STAGED
            self._ready_tick.pop(b, None)

    def release_staged(self, tick: int) -> None:
        """Begin transit for every STAGED preload ball (call at MATCH START — the AUTO volley
        begins here, B1). Each staged ball starts MOVING with a fresh transit deadline, so the
        preloads reach the turret ~one transit_time into AUTO and fire under the AUTO banner."""
        rt = tick + self._transit_ticks()
        for b, st in self._path_state.items():
            if st is PathState.STAGED:
                self._path_state[b] = PathState.MOVING
                self._ready_tick[b] = rt

    def unstage_all(self, tick: int) -> None:
        """Un-stage every STAGED ball into normal transit (call when the driver runs the
        intake during PRE_MATCH practice — practice is practice, B1). Same effect as
        ``release_staged`` but named for the practice-drive trigger; idempotent once nothing
        is STAGED."""
        self.release_staged(tick)

    def has_staged(self) -> bool:
        """True while any preload is still STAGED (PRE_MATCH, not yet released/un-staged)."""
        return any(st is PathState.STAGED for st in self._path_state.values())

    # -- introspection (HUD / tests) ----------------------------------------------------

    def path_state(self, ball: int) -> PathState | None:
        return self._path_state.get(ball)

    def jammed_count(self, robot: int) -> int:
        """Number of jammed balls currently in this robot's path (HUD / tests)."""
        return sum(
            1
            for b in self._fuel.hoppers[robot]
            if self._path_state.get(b) in (PathState.JAMMED_INTAKE, PathState.JAMMED_END)
        )

    def path_occupancy(self, robot: int) -> list[PathState]:
        """Front-to-back list of the PathState of each ball in this robot's path (HUD dots).
        Empty when the path is empty. A ball with no recorded substate (edge case) reports
        MOVING. This is a live read for the HUD's intake/intestine indicator — it is NOT in
        the recording (the recorded ``robot_hopper`` count + ``robot_intake_down`` cover the
        replay-facing signal; the per-ball jam colouring is a live-only nicety)."""
        return [self._path_state.get(b, PathState.MOVING) for b in self._fuel.hoppers[robot]]

    def _transit_ticks(self) -> int:
        from pwrdrive.core.match import TICK_DT

        return max(1, int(round(self._mc.transit_time / TICK_DT)))

    # -- the tick driver ----------------------------------------------------------------

    def approach_rates(self, v_app: float) -> tuple[float, float]:
        """(capture_rate, jam_intake_rate) at an approach speed, in m/s.

        The sweet spot Adam described: full capture up to ``capture_v_good``, decaying
        above it as the roller runs out of time to accelerate the ball; and a jam penalty
        that grows as the approach speed falls to zero, because nothing is driving the
        ball through the intestine.
        """
        ic = self._ic
        v = abs(float(v_app))
        if v <= ic.capture_v_good:
            rate = ic.capture_rate
        else:
            k = (v - ic.capture_v_good) / max(ic.capture_v_falloff, 1e-6)
            rate = ic.capture_rate / (1.0 + k * k)
        rate = max(rate, ic.capture_rate_min)

        slow = max(0.0, 1.0 - v / max(ic.jam_slow_v, 1e-6))
        jam = min(0.95, self._mc.jam_intake_rate + ic.jam_slow_extra * slow)
        return rate, jam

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
    ) -> list[FireRequest]:
        """Advance capture + flow-through by one control tick (see module doc for RNG order).

        Returns the ordered list of ``FireRequest``: front balls that have reached the end
        with a clear front and are ready to fire this tick. The Sim feeds these to the
        ShootingSystem, which calls back ``on_fired`` / ``on_dribbled``."""
        ic = self._ic
        fuel = self._fuel

        # Cooldowns tick down regardless of flags.
        np.maximum(self._extake_cd - 1, 0, out=self._extake_cd)
        np.maximum(self._shove_cd - 1, 0, out=self._shove_cd)
        np.maximum(self._recapture_cd - 1, 0, out=self._recapture_cd)
        # Clear the recapture owner once a ball's cooldown has fully elapsed (so it doesn't
        # linger and block a legitimate later intake by the same robot).
        self._recapture_robot[self._recapture_cd == 0] = -1

        in_play = fuel.state == FuelState.IN_PLAY
        pos = fuel.positions(data)  # (P, 3) view

        # Track which balls are inside SOME active box this tick (for dwell decay).
        in_any_box = np.zeros(fuel.pool_size, dtype=bool)

        # -- 1) capture / extake (per robot, index order) ---------------------------------
        for i in range(self._n):
            rx, ry, rz, yaw = robot_pose[i]

            if extake[i]:
                # Extake = Unclog: reverse-eject the FRONTMOST path ball out the intake.
                if self._extake_cd[i] == 0 and fuel.hoppers[i]:
                    self._eject_front(data, i, rx, ry, yaw, rng)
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
            bc = ic.capture_center
            bh = ic.capture_half
            inside = (
                in_play
                & (np.abs(lx - bc[0]) <= bh[0])
                & (np.abs(ly - bc[1]) <= bh[1])
                & (np.abs(lz - bc[2]) <= bh[2])
            )
            # Washing-machine fix: a ball this robot just dribbled is invisible to this
            # robot's intake until its recapture cooldown elapses (it is still loose fuel to
            # everyone else). Excluding it from ``inside`` means no dwell, no capture roll, and
            # no RNG draw for it — so the deterministic draw sequence is exactly as if the ball
            # had already drifted clear of the mouth.
            recap_blocked = (self._recapture_cd > 0) & (self._recapture_robot == i)
            inside &= ~recap_blocked
            in_any_box |= inside

            ids = np.flatnonzero(inside)
            for b in ids:
                if self._dwell_robot[b] in (-1, i):
                    self._dwell_robot[b] = i
                    self._dwell[b] += 1

            # Approach speed along the robot's own +x (the intake direction). Ball velocity
            # is not subtracted: loose fuel is near-stationary on carpet, and using the
            # robot's own speed keeps this a property the driver/policy controls.
            v_app = 0.0
            if robot_vel is not None:
                fx, fy = np.cos(yaw), np.sin(yaw)
                v_app = float(robot_vel[i, 0] * fx + robot_vel[i, 1] * fy)
            cap_rate, jam_rate = self.approach_rates(v_app)

            # Capture rolls: eligible = dwelled in this robot's box; ascending ball id.
            for b in ids:
                if len(fuel.hoppers[i]) >= self._mc.path_capacity:
                    break  # path full: no room to intake another ball.
                if self._dwell_robot[b] != i or self._dwell[b] < ic.dwell_ticks:
                    continue
                if rng.random() < cap_rate:
                    self._capture_into_path(data, int(b), i, tick, rng, jam_rate)
                    self._dwell[b] = 0
                    self._dwell_robot[b] = -1
                elif abs(v_app) >= ic.bounce_min_v:
                    self._bounce_off(data, int(b), i, yaw, v_app, rng)
                    self._dwell[b] = 0
                    self._dwell_robot[b] = -1

        # Balls no longer in any active box lose their dwell.
        stale = ~in_any_box & (self._dwell_robot >= 0)
        self._dwell[stale] = 0
        self._dwell_robot[stale] = -1

        # -- 2) advance transit + end-of-transit jam rolls (per robot, front-to-back) ------
        # A disabled robot's mechanism halts entirely (no transit advance / jam rolls / fire).
        for i in range(self._n):
            if enabled[i]:
                self._advance_transit(i, tick, rng)

        # -- 3) collect fire requests (front ball ready + front clear) --------------------
        return self._collect_fire_requests(tick, enabled)

    # -- capture into the flow-through path --------------------------------------------

    def _bounce_off(
        self,
        data: mujoco.MjData,
        ball: int,
        robot: int,
        yaw: float,
        v_app: float,
        rng: np.random.Generator,
    ) -> None:
        """A failed capture at speed throws the ball back out (2 uniform draws).

        Without this a failed roll left the ball sitting in the mouth to be re-rolled next
        tick, so capture was effectively certain given contact and "bouncing off" could not
        happen. Ejecting it — plus a short refractory so this robot cannot immediately
        re-attempt the same ball — is what makes high-speed approaches actually fail.
        """
        ic = self._ic
        c, s = np.cos(yaw), np.sin(yaw)
        back = -abs(v_app) * ic.bounce_restitution
        lat = rng.uniform(-ic.bounce_lateral, ic.bounce_lateral)
        spin = rng.uniform(-ic.bounce_lateral, ic.bounce_lateral)
        vel = np.array([c * back - s * (lat + spin), s * back + c * (lat + spin), 0.0])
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
    ) -> None:
        """IN_PLAY -> HOPPERED (path). The ball may JAM in the intake mouth (seeded roll);
        otherwise it starts MOVING with a transit deadline. Capturing behind a jam ARMS the
        shove-through (handled in ``_advance_transit`` via the shove cooldown)."""
        fuel = self._fuel
        fuel.capture(data, ball, robot)  # appends to the back of the path FIFO.
        jr = self._mc.jam_intake_rate if jam_rate is None else jam_rate
        if rng.random() < jr:
            self._path_state[ball] = PathState.JAMMED_INTAKE
            self._ready_tick.pop(ball, None)
        else:
            self._path_state[ball] = PathState.MOVING
            self._ready_tick[ball] = tick + self._transit_ticks()
        # A ball captured BEHIND an existing jam is the "shover": the next _advance_transit
        # (shove_cd naturally at 0) begins clearing the jammed chain in quick succession
        # (Adam: "the ball shoves both balls through"). No explicit arming needed — the shove
        # logic in _advance_transit triggers whenever the front is jammed and cd has elapsed.

    # -- transit advance / jam / shove --------------------------------------------------

    def _advance_transit(self, robot: int, tick: int, rng: np.random.Generator) -> None:
        """For one robot: run the end-of-transit jam roll for balls reaching the end, and
        run the shove-through that clears jams when a fresh ball is behind them."""
        path = self._fuel.hoppers[robot]
        if not path:
            return

        # End-of-transit jam roll: a MOVING ball whose ready_tick arrived rolls to either
        # become READY (front-clear check happens in _collect_fire_requests) or JAMMED_END.
        # Process front-to-back for a deterministic draw order.
        for b in list(path):
            if self._path_state.get(b) is PathState.MOVING and tick >= self._ready_tick.get(
                b, 1 << 30
            ):
                if rng.random() < self._mc.jam_end_rate:
                    self._path_state[b] = PathState.JAMMED_END
                    self._ready_tick.pop(b, None)
                else:
                    self._path_state[b] = PathState.READY

        # Shove-through: if the front ball is jammed and there is at least one more ball
        # behind it (the "shover"), release the front jammed ball in quick succession. A
        # released jammed ball becomes READY (it will fire in _collect_fire_requests); the
        # SHOVER may itself jam (seeded). One release per shove_interval_ticks.
        if len(path) >= 2 and self._shove_cd[robot] == 0:
            front = path[0]
            fs = self._path_state.get(front)
            if fs in (PathState.JAMMED_INTAKE, PathState.JAMMED_END):
                # Unjam the front ball -> READY (fires this tick via _collect_fire_requests).
                self._path_state[front] = PathState.READY
                self._ready_tick.pop(front, None)
                self._shove_cd[robot] = max(1, self._mc.shove_interval_ticks)
                # The shover (next ball) may jam itself after shoving the front through.
                shover = path[1]
                if (
                    self._path_state.get(shover) is PathState.MOVING
                    and rng.random() < self._mc.jam_shover_rate
                ):
                    self._path_state[shover] = PathState.JAMMED_END
                    self._ready_tick.pop(shover, None)

    def _collect_fire_requests(self, tick: int, enabled: np.ndarray) -> list[FireRequest]:
        """Front balls that are READY with a clear front (nothing jammed ahead) fire this
        tick. A disabled robot produces no fire request (its mechanism is halted). With
        manual_fire the ready ball HOLDS instead — the Sim only forwards a request for it when
        Controls.shoot is asserted (the Sim filters; here we report the ready front ball and
        let the Sim gate on manual_fire)."""
        out: list[FireRequest] = []
        for i in range(self._n):
            if not enabled[i]:
                continue
            path = self._fuel.hoppers[i]
            if not path:
                continue
            front = path[0]
            if self._path_state.get(front) is PathState.READY:
                out.append(FireRequest(robot=i, ball=front))
        return out

    # -- callbacks from the ShootingSystem (fire outcome) -------------------------------

    def on_fired(self, robot: int, ball: int) -> None:
        """The ShootingSystem consumed the front ball (valid flight OR invalid dribble). Drop
        it from the path bookkeeping; the FuelSystem already popped the FIFO."""
        self._path_state.pop(ball, None)
        self._ready_tick.pop(ball, None)

    # -- extake (Unclog) ----------------------------------------------------------------

    def _eject_front(
        self,
        data: mujoco.MjData,
        robot: int,
        rx: float,
        ry: float,
        yaw: float,
        rng: np.random.Generator,
    ) -> None:
        """Reverse-eject the FRONTMOST path ball out the intake mouth (the real Unclog),
        with seeded velocity (2 uniform draws: forward-speed jitter, lateral jitter)."""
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
        ball = self._fuel.extake_front(data, robot, pos, vel)
        self._path_state.pop(ball, None)
        self._ready_tick.pop(ball, None)
