"""Scripted placeholder control policy (DESIGN §4, build step 3 deliverable 3).

Quality bar: "a placeholder that exercises the game loop", not a competitive auton. The
policy is a tiny 3-state loop per robot:

    SEEK   drive toward the nearest IN_PLAY fuel cluster with the intake running.
    RETURN once the hopper has fuel, drive toward the own ALLIANCE ZONE shooting spot
           (an AimPoint zone target from robot_code.md §5, hardcoded per alliance).
    SHOOT  inside the alliance zone with fuel in the hopper -> hold `shoot`; when the
           hopper empties, fall back to SEEK.

It is field-relative-holonomic (matches the swerve model) and reads a lightweight view of
the sim `State` each tick via ``observe`` before ``poll`` returns the command. Determinism:
the policy is a pure function of the observed state (no RNG), so two identical scripted
sessions step bit-identically.

AimPoint targets (robot_code.md §5, absolute blue-origin, target mirrored on red):
  * the real robot's FRONT_OF_HUB target is (4.63148, 4.0345) — essentially the CAD hub
    line (x≈4.6256). The scripted shooting spot sits a comfortable margin INSIDE the blue
    ALLIANCE ZONE (whose CAD boundary is x≈4.003, read from the field toml at runtime), so
    the bumper is legally in-zone (G407) while aiming down-field at the hub.

Zone boundaries are read from the field TOML at construction (they are CAD-derived — the
painted tape lines — not hardcoded here), so the scripted policy follows a CAD re-swap.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from pwrdrive.config.models import RobotParams
from pwrdrive.control.source import RobotCommand
from pwrdrive.core.fuel import FuelState
from pwrdrive.core.model import load_field

_FIELD_WIDTH = 8.069
_HUB_X = {"blue": 4.6256, "red": 11.9154}
_TURN_ROOM = 1.3  # m from the middle of the hub's line at which a turning robot clears it
_TURN_GAIN = 4.0  # 1/s
_TURN_MAX = 4.0  # rad/s
_TURN_DONE = 0.05  # rad


@lru_cache
def starts_on_the_line(field_file: Path) -> bool:
    return "start" in load_field(field_file).raw


class HomeTurn:
    """Turns a robot that started with its back to its hub, once, as soon as it has room. Only on a
    field whose file says where the starting line is: there robots start that way round."""

    def __init__(self, alliance: str, field_file: Path):
        self._on = starts_on_the_line(field_file)
        self._home = 0.0 if alliance == "blue" else np.pi
        self._hub_x = _HUB_X[alliance]
        self.reset()

    def reset(self) -> None:
        self._due: bool | None = None

    def omega(self, x: float, yaw: float) -> float:
        off = float(np.arctan2(np.sin(self._home - yaw), np.cos(self._home - yaw)))
        if self._due is None:
            self._due = self._on and abs(off) > np.pi / 2
        self._due = self._due and abs(off) > _TURN_DONE
        if not self._due or abs(x - self._hub_x) < _TURN_ROOM:
            return 0.0
        return float(np.clip(_TURN_GAIN * off, -_TURN_MAX, _TURN_MAX))


@lru_cache
def _zone_bounds(field_file: Path) -> dict[str, tuple[float, float]]:
    """(x_min, x_max) of each ALLIANCE ZONE from the field data (CAD painted-tape lines)."""
    fd = load_field(field_file)
    out = {}
    for alliance in ("blue", "red"):
        x_min, _, x_max, _ = fd.alliance_zone(alliance)
        out[alliance] = (float(x_min), float(x_max))
    return out


def _zone_line(alliance: str, field_file: Path) -> float:
    blue = alliance == "blue"
    return _zone_bounds(field_file)[alliance][1 if blue else 0]


def _shoot_spot(alliance: str, field_file: Path) -> tuple[float, float]:
    """A shooting spot ~1.2 m inside the alliance's ZONE boundary, centered on width, so
    G407 (bumper in own zone) is comfortably met while the robot faces its hub."""
    inwards = -1.2 if alliance == "blue" else 1.2
    return (_zone_line(alliance, field_file) + inwards, _FIELD_WIDTH / 2.0)


@dataclass
class _Obs:
    """Lightweight per-robot observation the app feeds the source each tick."""

    x: float
    y: float
    yaw: float
    hopper: int
    fuel_xy: np.ndarray  # (K, 2) IN_PLAY fuel positions.
    # Control ticks the intake has run with nothing leaving the turret (State.robot_feed_dry).
    # The one jam signal the real robot can actually produce — there is no ball sensor and no
    # fault bit that fires on a jam (intake.py). Defaults 0 for callers that pre-date it.
    feed_dry: int = 0
    # Whether the match is running (AUTO/TELEOP). A scripted TELEOP source is a "disabled
    # robot" in PRE_MATCH — like a real FRC robot before the match, it outputs zero until the
    # match starts (B2 fix, cold-start review). Defaults True so any caller that pre-dates
    # this field keeps the old always-drive behavior for its own (human/sandbox) sources.
    match_running: bool = True


class ScriptedSource:
    """A scripted placeholder policy for one robot (DESIGN §4). Stateless across resets
    apart from the coarse phase; a pure function of the observation otherwise."""

    def __init__(self, robot_params: RobotParams, alliance: str, field_file: Path):
        self._rp = robot_params
        self._alliance = alliance  # "blue" or "red"
        self._obs: _Obs | None = None
        self._line = _zone_line(alliance, field_file)
        self._spot = _shoot_spot(alliance, field_file)
        self._turn = HomeTurn(alliance, field_file)

    def reset(self) -> None:
        self._turn.reset()

    def observe(self, obs: _Obs) -> None:
        self._obs = obs

    def _in_own_zone(self, x: float) -> bool:
        if self._alliance == "blue":
            return x <= self._line
        return x >= self._line

    def _drive_toward(self, tx: float, ty: float) -> tuple[float, float]:
        """Field-relative velocity toward (tx, ty), capped to the command envelope."""
        obs = self._obs
        dx = tx - obs.x
        dy = ty - obs.y
        dist = float(np.hypot(dx, dy))
        if dist < 1e-6:
            return 0.0, 0.0
        # Ease off near the target so the robot settles instead of oscillating.
        speed = min(self._rp.max_vel, max(0.6, dist))
        return dx / dist * speed, dy / dist * speed

    def poll(self) -> RobotCommand:
        obs = self._obs
        if obs is None:
            return RobotCommand()

        # PRE_MATCH: a scripted robot is a DISABLED robot until the match starts (B2 fix) —
        # like a real FRC robot on its line before AUTO, it outputs zero (no drive, no intake)
        # so battleroom robots stay bit-still on their starting lines until M. Human sources
        # are unaffected (they are a different source type; sandbox free-drive is the feature).
        if not obs.match_running:
            return RobotCommand()
        turn = self._turn.omega(obs.x, obs.yaw)

        # HOLD + AUTO-FIRE: in own zone with fuel in the path -> hold; the flow-through
        # mechanism auto-fires it out the turret (no shoot button, mechanism rebuild). Keep
        # the intake ready so a ball we roll over still feeds.
        if obs.hopper > 0 and self._in_own_zone(obs.x):
            return RobotCommand(vx=0.0, vy=0.0, omega=turn, intake_active=True)

        # RETURN: have fuel but not yet in the zone -> drive to the shooting spot (it
        # auto-fires once the bumpers are inside the alliance zone).
        if obs.hopper > 0:
            vx, vy = self._drive_toward(*self._spot)
            return RobotCommand(vx=vx, vy=vy, omega=turn, intake_active=True)

        # SEEK: path empty -> drive to the nearest IN_PLAY fuel with intake running.
        if obs.fuel_xy is not None and len(obs.fuel_xy):
            d2 = (obs.fuel_xy[:, 0] - obs.x) ** 2 + (obs.fuel_xy[:, 1] - obs.y) ** 2
            k = int(np.argmin(d2))
            vx, vy = self._drive_toward(float(obs.fuel_xy[k, 0]), float(obs.fuel_xy[k, 1]))
            return RobotCommand(vx=vx, vy=vy, omega=turn, intake_active=True)

        # No fuel visible -> idle with intake ready.
        return RobotCommand(intake_active=True)


def observe_from_state(state, robot_index: int) -> _Obs:
    """Build a ScriptedSource observation from a sim `State` (app helper)."""
    fuel_in_play = state.fuel_state == int(FuelState.IN_PLAY)
    fuel_xy = state.fuel_pos[fuel_in_play][:, :2].astype(float)
    return _Obs(
        x=float(state.robot_pose[robot_index, 0]),
        y=float(state.robot_pose[robot_index, 1]),
        yaw=float(state.robot_pose[robot_index, 2]),
        hopper=int(state.robot_hopper[robot_index]),
        fuel_xy=fuel_xy,
        match_running=bool(state.match.running),
        feed_dry=int(getattr(state, "robot_feed_dry", (0,) * (robot_index + 1))[robot_index]),
    )


# --------------------------------------------------------------------------------------
# Auton routine: auton_shoot (DESIGN §4, task deliverable 2)
# --------------------------------------------------------------------------------------

# ROBOT STARTING LINE band inside each ALLIANCE ZONE (assets/field/rebuilt_2026_v2.toml
# zones + battleroom start poses). The whole band x in [1.5, 2.9] blue / mirror red is
# clear of every field collider, so a shooting hold-point here is always G407-legal and
# never near the center line (G403 cannot be violated by a robot that never leaves it).
_AUTON_HOLD_X_BLUE = 2.4
_AUTON_HOLD_X_RED = 16.541 - 2.4
# Max sideways (y) nudge from the start pose while hunting for a clear shot, and the
# per-nudge step. Bounded well inside the field width so the robot stays in its own zone.
_AUTON_NUDGE_MAX = 0.9  # m from the start y
_AUTON_NUDGE_STEP = 0.35  # m per nudge attempt
# Ticks a shot may stall (path not dropping) before the robot nudges sideways to try to
# clear a blocked line of sight. Must clear the QUEUE's own inter-shot gap — one ball pitch
# of feed travel, 0.44 s at the measured feed speed (mechanism.transit_time) — or a healthy
# cadence reads as a block. 40 ticks = 0.8 s leaves most of a gap in hand.
_AUTON_STALL_TICKS = 40

# Center line (field mid-x). A blue robot must keep its bumper from going FULLY across it
# (G403); the near collect target sits a safe margin short of the line on the robot's own
# side so the bumper only ever straddles the line at most (never fully across).
_CENTER_X = 16.541 / 2.0
# How far short of the center line the collect target sits (keeps the bumper G403-legal:
# bumper half-length ~0.457 m, so 0.9 m of standoff means the front face barely reaches the
# line and the center stays well back). The near neutral-pile edge is ~0.91 m from center.
_AUTON_COLLECT_STANDOFF = 0.9
# Unclog reflex. A jam does not clear itself (intake.py) and a path jammed at capacity has
# no room for the ball that would shove it, so the only way out is the real Unclog button.
# The floor here is a FULL EMPTY-PATH TRANSIT (2.2 s at the measured feed speed) plus a
# spin-up: below that the routine unclogs a perfectly healthy ball halfway down the
# intestine. 200 ticks = 4 s is comfortably past it and still far shorter than a jam lasts.
# The signal is one the real robot can produce (obs.feed_dry).
_AUTON_UNCLOG_AFTER = 200
_AUTON_UNCLOG_TICKS = 12  # extake_interval_ticks is 5, so this ejects two balls.


class AutonShootSource:
    """The default autonomous routine (``auton_shoot``) — realistic and rules-legal, rebuilt
    for the flow-through mechanism (no shoot button; balls AUTO-FIRE out the turret).

    Phase 1 (FIRE PRELOADS): the robot starts on its ROBOT STARTING LINE inside its own
    ALLIANCE ZONE with its path preloaded (min(preload, path_capacity) balls). It holds the
    start line with the intake ready; the flow-through mechanism auto-fires the preloads out
    the turret — reliably scoring them as AUTO fuel (which drives the SHIFT-1 hub schedule).

    Phase 2 (COLLECT + RETURN): once the path empties, the robot DRIVES toward the near edge
    of the neutral pile — staying a safe margin short of the center line so its bumper never
    goes fully across (G403-legal) — with the intake running to grab a ball or two, then
    RETURNS to the start line where the ball auto-fires. This makes autons visibly drive
    during AUTO (Adam explicitly wants that). It loops collect->return->fire until AUTO ends.

    If auto-fire stalls (path not dropping while holding in-zone — a line-of-sight block by a
    robot standing between it and the hub), it steps sideways in y (bounded, alternating,
    staying in its own zone) to clear the line. If the stall outlasts even that, it reads the
    jam off ``obs.feed_dry`` and runs Unclog: a jam clears only by being shoved by a newly
    intaked ball, and a path jammed at capacity has no room for one. Determinism: a pure
    function of the observation plus small integer counters reset with the robot (no RNG)."""

    def __init__(self, robot_params: RobotParams, alliance: str, field_file: Path):
        self._rp = robot_params
        self._alliance = alliance  # "blue" or "red"
        self._obs: _Obs | None = None
        self._hold_x = _AUTON_HOLD_X_BLUE if alliance == "blue" else _AUTON_HOLD_X_RED
        # Collect target x: a safe standoff short of the center line, on the robot's own side.
        if alliance == "blue":
            self._collect_x = _CENTER_X - _AUTON_COLLECT_STANDOFF
        else:
            self._collect_x = _CENTER_X + _AUTON_COLLECT_STANDOFF
        self._turn = HomeTurn(alliance, field_file)
        self.reset()

    def reset(self) -> None:
        """Re-arm the routine (call on a sim reset). Clears the nudge/stall/phase state."""
        self._start_y: float | None = None  # captured from the first observation.
        self._prev_hopper: int | None = None
        self._stall = 0
        self._nudge = 0  # signed nudge index; magnitude*step = current y offset.
        self._collecting = False  # True while driving out to grab a ball.
        self._unclog = 0  # ticks of extake left to run.
        self._turn.reset()

    def observe(self, obs: _Obs) -> None:
        self._obs = obs
        if self._start_y is None:
            self._start_y = obs.y

    def _hold_target(self) -> tuple[float, float]:
        """The current shooting hold point (start line x, start y +/- nudge)."""
        ny = (self._start_y or 0.0) + self._nudge * _AUTON_NUDGE_STEP
        return self._hold_x, ny

    def _drive_toward(self, tx: float, ty: float) -> tuple[float, float]:
        obs = self._obs
        dx, dy = tx - obs.x, ty - obs.y
        dist = float(np.hypot(dx, dy))
        if dist < 1e-6:
            return 0.0, 0.0
        speed = min(self._rp.max_vel, max(0.4, dist))
        return dx / dist * speed, dy / dist * speed

    def _on_own_side(self, x: float) -> bool:
        """True while the collect target is still on the robot's own side of the center."""
        return x < self._collect_x if self._alliance == "blue" else x > self._collect_x

    def poll(self) -> RobotCommand:
        obs = self._obs
        if obs is None:
            return RobotCommand()

        # UNCLOG: the intake has been running with nothing coming out the turret for far
        # longer than any feed gap, so the path is jammed. Hold still and reverse it out —
        # a path jammed at capacity has no room left for the ball that would shove it.
        if self._unclog > 0 or obs.feed_dry >= _AUTON_UNCLOG_AFTER:
            self._unclog = _AUTON_UNCLOG_TICKS if self._unclog <= 0 else self._unclog - 1
            self._stall = 0
            return RobotCommand(extake=True)

        turn = self._turn.omega(obs.x, obs.yaw)

        # PHASE 2 — path empty: collect from the near pile, then return to fire.
        if obs.hopper <= 0:
            self._prev_hopper = obs.hopper
            self._stall = 0
            self._collecting = True
            # Drive out toward the nearest IN_PLAY fuel in the CORRIDOR between the hold line
            # and the collect edge, with the intake running. Fall back to the collect edge.
            # The corridor, not the whole half: "on our own side" also admits fuel piled
            # against the robot's own alliance wall BEHIND the start line, and a robot that
            # picks one of those drives into its own corner, presses on the wall and spends
            # the rest of AUTO reaching for a ball the wall keeps 0.4 m out of the mouth.
            tx, ty = self._collect_x, (self._start_y or obs.y)
            if obs.fuel_xy is not None and len(obs.fuel_xy):
                lo, hi = sorted((self._hold_x, self._collect_x))
                fx = obs.fuel_xy[:, 0]
                own = obs.fuel_xy[(fx > lo) & (fx < hi)]
                if len(own):
                    d2 = (own[:, 0] - obs.x) ** 2 + (own[:, 1] - obs.y) ** 2
                    k = int(np.argmin(d2))
                    tx, ty = float(own[k, 0]), float(own[k, 1])
            vx, vy = self._drive_toward(tx, ty)
            return RobotCommand(vx=vx, vy=vy, omega=turn, intake_active=True)

        # PHASE 1/RETURN — path has fuel: return to the hold line (auto-fire does the rest).
        # A ball just entered the path -> stop collecting and head home to fire it.
        self._collecting = False

        # Detect a stalled auto-fire (path not dropping while holding in-zone): most likely a
        # blocked line of sight. Step sideways to try to clear it.
        if self._prev_hopper is not None and obs.hopper >= self._prev_hopper:
            self._stall += 1
        else:
            self._stall = 0  # a ball left -> firing works from here.
        self._prev_hopper = obs.hopper
        if self._stall >= _AUTON_STALL_TICKS:
            self._stall = 0
            # Alternate the nudge outward (0 -> +1 -> -1 -> +2 -> -2 ...), bounded.
            step = abs(self._nudge) + 1
            if step * _AUTON_NUDGE_STEP > _AUTON_NUDGE_MAX:
                step = 1  # exhausted the band; sweep again from the inside.
            self._nudge = -step if self._nudge >= 0 else step

        tx, ty = self._hold_target()
        # Drive to the hold point; keep the intake ready so a ball we pass over still feeds.
        # The flow-through mechanism auto-fires whenever the bumpers are in the zone + valid.
        vx, vy = self._drive_toward(tx, ty)
        return RobotCommand(vx=vx, vy=vy, omega=turn, intake_active=True)


def build_auton_source(routine: str, robot_params: RobotParams, alliance: str, field_file: Path):
    """Construct an auton source by routine name (DESIGN §4). The only routine in v1 is
    ``auton_shoot``; the seam accepts more later. Raises on an unknown name."""
    if routine == "auton_shoot":
        return AutonShootSource(robot_params, alliance, field_file)
    raise ValueError(f"unknown auton routine {routine!r} (known: 'auton_shoot')")
