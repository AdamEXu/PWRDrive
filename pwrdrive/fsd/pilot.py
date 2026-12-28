"""Self-driving for one robot: engages from where the robot is, keeps two goals ahead, follows the
path and holds the robot off what it would hit."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from pwrdrive.config.models import Config, MatchRules
from pwrdrive.core import aiming, ballistics
from pwrdrive.core.bump_shape import bump_shape
from pwrdrive.core.model import BUMPER_CLEARANCE, load_field

from . import shifts
from .field_map import HALF, STAND, FieldMap
from .goals import (
    CRUISE,
    MUZZLE,
    REACHED_M,
    STAY,
    Goal,
    Goals,
    Kind,
    Plan,
    fastest_shot,
)
from .lookahead import OUTLINE, candidates, choose, room_beside, steer, way_in, way_out
from .path import ACCEL, Path, make_path, straight
from .rim import Rim
from .shown import overlay

DT = 0.02
REPLAN_TICKS = 5
TOP_SPEED = 3.0
TRENCH_SPEED = 2.4
BESIDE_SPEED = 1.0  # as close to a structure as the robot can turn
PICKUP_SPEED = 1.6  # the most balls a minute: faster, more of them bounce away
IN_THE_HUB = 0.45  # m from the middle of the opening, which is 0.53 m in radius
TURN_RATE = 5.0
REACT_S = 0.15  # s before a new command has moved the robot: the wheels steer first
TOLERANCE = 0.2  # m, how near the path passes the goal
BLOCKED_S = 0.5  # s below BLOCKED_SPEED before the goal is swapped
BLOCKED_SPEED = 0.2
BACK_OUT_TICKS = 25
ABOUT_FACE = 2.4  # rad
BACK_OUT_SPEED = 1.2
SHOVE_TICKS = 75  # that the other robots are left out of the plan when they box this one in
TURN_WEIGHT, SQUARE_WEIGHT = 0.35, 2.0  # of the heading, in the open and at a trench
TRENCH_AHEAD = 12  # path points
LEFT_TRENCH = 0.6  # m from a trench at which a robot crosswise in it may turn
OTHER_WAY = 0.5, 1.0  # added to the price of a metre of another way round; while a person drives
HELD = 0.4  # by which another goal must be better while a person drives
HOLD_TICKS = 50  # that it has to stay so all along
SETTLE_TICKS = 50  # after engaging, turn back on the spot instead of swinging round
TURNS_WITHIN = 1.8  # m before a trench by which it is square to it unless it still is not
EITHER_SIDE = 0.35  # m about the middle of a bump within which it goes on the way it had chosen
BESIDE_IT = 40  # points of the last path among which the robot is looked for
STRAIGHT_ON = 60  # points of a path that are looked at for the way round it takes
ANOTHER_WAY = 0.9  # m off the last path
LEAVE_BUMP = 2.0  # m/s, enough to not hang on the crest
ACROSS_BAR = math.radians(60)  # off straight over a depot bar: wheels at rest climb it no other way
PERCHED_TICKS = 25  # at rest on a bump before the robot counts as hanging on its crest
OFF_PATH = 0.5  # m, farther than this from its path the robot has to get there first
UPRIGHT = 0.8
JAMMED_TICKS = 15  # that a ball due to leave has not left
NOT_COMING_TICKS = 50  # the same, when nothing says that it may leave now
UNCLOG_TICKS = 3  # one ball back out of the intake
LATE_S = 0.6  # s after a ball is due by which it is gone
EARLY_S = 0.2  # s before that at which it may be
SWING_S = 0.5  # s before a ball is due from which the turret points where it may go from here
LINE_UP_S = 2.0  # s kept for lining up on the first ball at home
OUT_AND_BACK = 9.0  # s below which leaving our zone for more balls is not worth it
CHANGE_BACK_S = 2.0  # s later than that before what was decided on the way home is undone
ENOUGH = 6  # balls on our side worth driving home for while our hub pays
EACH_S = 1.5  # s that scoring one of them takes
LAST_PASS = 12.0  # s before the end of the match after which a pass is of no more use
STANDOFF = 0.8  # m from the first ball at which the robot waits for its time
APPROACH_S = 0.7  # s it takes from there
NONE_LEFT_TICKS = 50  # without a ball to be had on our side before the robot leaves for more
AT_WALL = 0.12  # m from its goal at which a robot up against a wall has arrived
WALL_SPEED = 0.6
TAKEN = 0.95  # m from its centre: a ball another robot is about to take or stands on
OUT_OF_THE_MOUTH = 4  # ticks more than between two shots before there is room for the next ball
PUSHED_TICKS = 20  # that a ball in front of the intake is not taken in after that
STUCK_TICKS = 200  # still jammed after this long: the ball that would push has no way in
SAID_TICKS = 75  # after a shot during which the robot is said to be shooting
SOON = 45  # ticks before a ball is due from which the robot moves no faster than it can shoot
SHOOTS_WITHIN = 2.5  # m, as far as it gets in that time
DOCK = 0.6  # m from a given point: the last stretch is driven straight at it
DOCK_GAIN, DOCK_SPEED, DOCK_TURN = 2.5, 1.0, 4.0  # 1/s, m/s, 1/s
IN_THE_WAY = 1.3  # m between centres
BESIDE_IT_SPEED = 0.5  # m/s past a robot that stands by the point
MAKE_ROOM_SPEED = 0.3  # m/s back from it where the robot cannot turn to go in
STANDS = 0.1  # m/s
SQUARED = 0.1  # rad from the heading that fits beside it, before the robot goes in
DOCK_STILL = 0.04  # m and rad within which the robot is let come to rest


@dataclass(slots=True)
class Drive:
    vx: float = 0.0
    vy: float = 0.0
    omega: float = 0.0
    intake: bool = False
    shoot: bool = False
    extake: bool = False
    aim: tuple[float, float] | None = None  # where the turret points, None for our hub
    lift: bool = False  # the intake up: lowered, it can hold the wheels off a bump's crest
    fold: bool = False  # the intake off the floor, low enough for a trench


@dataclass(slots=True)
class GoalChange:
    tick: int
    goal: Goal
    reached: bool
    why: str = ""


@dataclass
class Pilot:
    config: Config
    field: FieldMap
    robot: int = 0
    engaged: bool = False
    why_off: str = "off"
    goal: Goal | None = None
    beyond: Goal | None = None
    path: Path | None = None
    point: Goal | None = None  # a given point to stop at, instead of its own play
    heading: float | None = None  # rad at that point, None for any
    changes: list[GoalChange] = field(default_factory=list)

    def __post_init__(self):
        entry = self.config.robots[self.robot]
        alliance = str(entry.alliance.value)
        self._side = 0 if alliance == "red" else 1  # in the match block
        spec = load_field(self.config.field_file)
        both = [spec.hub(name) for name in ("blue", "red")]
        hubs = np.array([(*np.subtract(h["center"], h["half"][:2]),
                          *np.add(h["center"], h["half"][:2])) for h in both])  # fmt: skip
        self.goals = Goals(self.field, (spec.length, spec.width), spec.alliance_zone(alliance),
                           alliance == "red", hubs)  # fmt: skip
        self.plan: Plan | None = None
        self._breaks = self.config.match.rules is not MatchRules.OLD
        self._broken = False
        self._park: Goal | None = None  # where it stays with a broken intake
        self.now = shifts.Hub(True, 0.0)
        self._stock, self._last_pass, self._last_score = 0, -(10**9), -(10**9)
        self._ticks = self._unknown = self._held = self._none_left = 0
        self._slow = self._backing = self._shove = 0
        self._way_out = np.zeros(2)
        self._preview = False
        self._grids: tuple[np.ndarray, np.ndarray] | None = None  # to the path's two goals
        self._previewed = 0  # the tick
        self._turn: int | None = None  # the path's at the goal, None until there is one
        self._start: int | None = None  # the same for how it sets off
        self._leaving = 0.0  # which way off the bump it is on
        shapes = [bump_shape(b) for b in spec.raw["bumps"]]
        # A wheel finds a foothold on a top that is wider than it is.
        self._sharp = all(s.top < self.config.robot_params.wheel_radius for s in shapes)
        # Half the distance between wheels astride a crest that just touches the belly.
        self._astride = min(
            (BUMPER_CLEARANCE * s.run / (s.height - s.lip) + s.top for s in shapes),
            default=math.inf,
        )
        self._perched = 0  # ticks at rest on it
        self._aslant = False  # how it last tried to get off a depot's bar
        boxes = spec.raw.get("solids", {}).get("boxes", ())
        self._bars = [(*b["at"][:2], *b["half"][:2]) for b in boxes if "_bar_front" in b["name"]]
        self._way_there: np.ndarray | None = None  # the points of the last path
        self._tempted: list[int | None] = [None, None]  # since when another goal, next is better
        self._blocked_at: tuple[int, float, float] | None = None
        self._avoid: list[tuple[int, tuple[float, float]]] = []
        self._aboard: list[int] = []  # the tick each ball was taken in, the next to leave first
        self._stuck = self._fire = self._at_hub = self._shot_at_hub = False
        self._home, self._opens, self._aim = 0.0, 0.0, None
        # s from the intake to the muzzle, s between two shots
        self._way, self._gap = self.config.feed_times(self.robot)
        self._ways = deque([self._way] * 3, maxlen=9)
        self._quick = self._way - EARLY_S  # s the fastest ball takes
        self._full = self.config.path_limit(self.robot)
        self._holds = self.config.stores_balls(self.robot)
        self._clears_itself = self.config.has_our_intake(self.robot)
        self._collect = self._waited = self._crosswise = self._lift = False
        self.in_zone = 0  # balls on the floor of our zone
        self._pushed = 0
        self._stuck_at = 0
        self._last_shot = self._overdue = self._due = self._unclog = self._freed = 0
        self._wheels, self._sent, self._yaw = np.zeros(4), np.zeros(3), 0.0
        self._z = 0.25
        self._now = (0.0, 0.0)
        opening = spec.hub_opening_center(alliance, self.config.shooting.hub_opening_z)
        self._hub = tuple(float(v) for v in opening)
        self._floor = 0.5 * self.config.fuel.diameter
        if spec.opening_flats:
            self.goals.mind_rim(Rim(self.config, self.robot, self._hub, self._z, self.field,
                                    alliance == "red", PICKUP_SPEED))  # fmt: skip

    @property
    def hub_xy(self) -> tuple[float, float]:
        return self._hub[:2]

    @property
    def stop(self) -> Goal | None:
        """Where the robot is to come to rest, None while it keeps moving."""
        return self.point or self._park

    def refusal(self, state) -> str:
        """Why self-driving cannot be engaged now, "" when it can."""
        match = self.config.match
        if int(state.match.match_state) == 0 and match.practice_mode and not match.practice_drive:
            return "the robot is disabled until the match starts"
        if int(state.match.match_state) == 3:
            return "the match is over, the robot is disabled"
        if int(state.match.match_state) == 1 and self.config.match.strict_auto_lockout:
            return "strict AUTO: the robot runs its own routine"
        return "the robot has tipped over" if self.tipped(state) else ""

    def tipped(self, state) -> bool:
        _, x, y, _ = state.robot_quat[self.robot]
        return bool(1.0 - 2.0 * (x * x + y * y) < UPRIGHT)

    def engage(self, state) -> str:
        """Starts on the goals of the last `preview`, if there was one."""
        why = self.refusal(state)
        if why:
            self.why_off = why
            return why
        self.engaged, self.why_off = True, ""
        self._waited = True  # what is inside already says nothing about how long a ball takes
        self._unknown = int(state.robot_hopper[self.robot])  # may leave at any moment
        self._aboard, self._stuck, self._at_hub = [], False, False
        self._last_shot = self._last_pass = self._last_score = -(10**9)
        self._overdue = self._unclog = self._freed = self._pushed = self._stuck_at = 0
        self.path = self.point = self._park = None
        self._ticks = self._slow = self._backing = self._shove = self._perched = 0
        self._blocked_at = None
        self._wheels = np.zeros(4)
        self._sent = state.robot_last_controls[self.robot].astype(float)
        self._yaw = float(state.robot_pose[self.robot, 2])
        return ""

    def disengage(self, why: str = "off") -> None:
        self.engaged, self.why_off = False, why
        self.goal = self.beyond = self.path = self.point = self.plan = None
        self._park = None
        self._none_left, self._turn, self._start, self._way_there = 0, None, None, None
        self._tempted = [None, None]
        self._avoid.clear()

    def preview(self, state) -> None:
        """Plan as if engaged now, without driving."""
        since, self._previewed = int(state.tick) - self._previewed, int(state.tick)
        why = self.engage(state)
        if why:
            self.disengage(why)
            return
        self._z = float(state.robot_z[self.robot])
        self._preview = True
        try:
            self._decide(state)
        finally:
            self._preview = self.engaged = False
        self.changes.clear()
        if self._none_left:
            self._none_left += since - 1

    def refresh(self, state) -> None:
        """The path of the last `preview` anew from where the robot is now, to the same goals. What
        that was made of is of a moment ago: where it leads another way round, a new `preview`."""
        if self.path is None:
            return
        if self._park is not None:
            self.preview(state)
            return
        x, y, self._yaw = (float(v) for v in state.robot_pose[self.robot])
        self._now = x, y
        vx, vy = (float(v) for v in state.robot_vel[self.robot, :2])
        self.now = shifts.hub(state.match, self._side)
        self._opens = self._until_open(self._flight(x, y))
        robots = self._others(state)
        x, y = self._begin(x, y, vx, robots)
        path = self._route(state, x, y, vx, vy, robots[:, [0, 1, 3, 4]])
        off = path.xy[:STRAIGHT_ON:5, None] - self._from_here(x, y)[None]
        if np.hypot(off[..., 0], off[..., 1]).min(axis=1).max() > ANOTHER_WAY:
            self.preview(state)
        else:
            self.path = path

    def go_to(self, x: float, y: float, heading: float | None = None) -> None:
        """Drive to a point and stop there, until `own_play`."""
        self.point, self.heading = Goal(Kind.POINT, x, y), heading
        self.goal = self.beyond = self.point
        self.path = self._park = self._way_there = None

    def own_play(self) -> None:
        self.point = self.goal = self.beyond = self.path = self._way_there = None

    def ahead(self, state, points: int, step_s: float) -> np.ndarray:
        """Where the plan has the robot now and every `step_s` from now on, at its planned speed."""
        p, here = self.path, state.robot_pose[self.robot, :2].astype(float)
        if self._docked_still(state):
            return np.tile(here, (points, 1))
        k = int(np.argmin(np.hypot(*(p.xy[:15] - here).T)))
        ds, pace = np.diff(p.s[k:]), np.maximum(0.5 * (p.v[k + 1 :] + p.v[k:-1]), 0.1)
        at = np.concatenate(([0.0], np.cumsum(ds / pace)))
        t, off = np.arange(points) * step_s, p.xy[k] - here
        gap = float(np.hypot(*off))
        lead = gap / LEAVE_BUMP if gap > OFF_PATH else 0.0
        after = np.maximum(t - lead, 0.0)
        if self._waiting():
            wait = self._opens - APPROACH_S
            slow = np.maximum(np.minimum(pace, self._standoff(*here) / wait), 1e-6)
            crept = np.interp(np.minimum(after, wait),
                              np.concatenate(([0.0], np.cumsum(ds / slow))), at)  # fmt: skip
            after = crept + np.maximum(after - wait, 0.0)
        s = np.interp(after, at, p.s[k:])
        out = np.column_stack([np.interp(s, p.s, p.xy[:, c]) for c in (0, 1)])
        out[t < lead] = here + np.outer(t[t < lead] / max(lead, 1e-6), off)
        out[0] = here
        return out

    def _docked_still(self, state) -> bool:
        x, y, yaw = (float(v) for v in state.robot_pose[self.robot])
        if self.stop is None or self.stop.distance(x, y) >= DOCK or self._backing:
            return False
        out = self._dock(x, y, yaw, self._others(state))
        return out.vx == out.vy == 0.0

    def _others(self, state) -> np.ndarray:
        keep = np.arange(len(state.robot_pose)) != self.robot
        seen = state.robot_pose[keep], state.robot_vel[keep, :2]
        return np.column_stack(seen).astype(float)

    def drive(self, state) -> Drive:
        """The command for this tick. Call once per tick while engaged."""
        # The state echoes the command the wheels have acted on, which is the one before `_sent`.
        steer(self._wheels, state.robot_last_controls[self.robot].astype(float), self._yaw)
        self._yaw = float(state.robot_pose[self.robot, 2])
        self._z = float(state.robot_z[self.robot])
        out = self._decide(state)
        self._sent = np.array((out.vx, out.vy, out.omega))
        return out

    def _decide(self, state) -> Drive:
        why = self.refusal(state)
        if why:
            self.disengage(why)
            return Drive()
        x, y, yaw = (float(v) for v in state.robot_pose[self.robot])
        self._now = x, y
        vx, vy = (float(v) for v in state.robot_vel[self.robot, :2])
        speed = math.hypot(vx, vy)
        robots = self._others(state)
        if self._shove:
            self._shove -= 1
            robots = robots[:0]
        self._track(state)
        self._broken = self._breaks and bool(state.robot_intake_destroyed[self.robot])
        if self.point is not None:
            self.now = shifts.hub(state.match, self._side)
        elif self._broken:
            self._play_without_intake(state, x, y)
        else:
            self._park = None
            self._choose_plan(state, x, y)
        docked = self.stop is not None and self.stop.distance(x, y) < DOCK
        self._point(state, x, y, yaw)
        if self.goal is not None and self.stop is None and self._reached(state, x, y):
            self._advance(state, True, "")
        if self._ticks == 0 and self._across_a_mouth(x, y, yaw):
            way = way_out(self.field.near, robots, np.array((x, y, yaw)))
            if way is not None:
                self._way_out, self._backing = way, BACK_OUT_TICKS
        waiting = docked or self._waiting()
        self._slow = self._slow + 1 if speed < BLOCKED_SPEED and not waiting else 0
        on_bump = bool(self._off_bump(x, y, vx, robots))
        self._lift = on_bump and (self._lift or self._slow * DT >= BLOCKED_S)
        if self._hangs(on_bump and self._over_crest(x, yaw), on_bump, speed):
            self._lift, self._slow, self._backing = True, 0, 0
        if self._slow * DT >= BLOCKED_S and self.goal is not None:
            if self.stop is None:
                self._avoid.append((state.tick, self.goal.xy))
                self._advance(state, False, "blocked")
                self.goal = self.beyond = self._way_there = None
            self._slow = 0
            again, self._blocked_at = self._blocked_at, (int(state.tick), x, y)
            way = way_out(self.field.near, robots, np.array((x, y, yaw)))
            again = again and state.tick - again[0] < 150 and math.dist(again[1:], (x, y)) < 0.3
            self._aslant = not (again and self._aslant)
            over = self._off_bar(x, y)
            if over is None:
                over = self._from_behind_posts(x, y)
            if over is not None:
                self._way_out, self._backing = over, 2 * BACK_OUT_TICKS
            elif again:
                self._shove = SHOVE_TICKS
            elif way is not None:
                self._way_out, self._backing = way, BACK_OUT_TICKS
        if self.path is None or self.goal is None or self._ticks % REPLAN_TICKS == 0:
            self._plan(state, x, y, vx, vy, robots)
        self._ticks += 1
        if self.path is None or self._preview:
            return Drive(aim=self._aim)
        if docked and not self._backing and not on_bump:
            shoot = self.point is None and self._fire
            return replace(self._dock(x, y, yaw, robots), aim=self._aim, shoot=shoot,
                           fold=self._broken)  # fmt: skip
        out = self._follow(state, x, y, yaw, robots)
        out.aim, out.lift, out.fold = self._aim, self._lift, self._broken
        if self.point is not None:
            out.shoot = False
            return out
        if self._broken:
            return out
        out.intake = self._collect
        if self._mouth_blocked(state, x, y, yaw):
            self._unclog = UNCLOG_TICKS
        out.extake, self._unclog = self._unclog > 0, max(self._unclog - 1, 0)
        return out

    def _mouth_blocked(self, state, x, y, yaw) -> bool:
        """A ball stuck in the intake itself keeps the next one out: the robot pushes that one
        along with room left inside, or stays jammed. Nothing helps then but to spit the stuck one
        out."""
        if self._clears_itself:
            return False
        i = self.robot
        held = int(state.robot_hopper[i])
        dx, dy = state.fuel_pos[:, 0] - x, state.fuel_pos[:, 1] - y
        c, s = math.cos(yaw), math.sin(yaw)
        ahead, aside = c * dx + s * dy, c * dy - s * dx
        there = (state.fuel_state == 0) & (ahead > 0.4) & (ahead < 0.6) & (np.abs(aside) < 0.25)
        room = self._collect and (0 < held < self._full or (held and self._stuck))
        clear = held == 0 or state.tick - self._aboard[-1] > OUT_OF_THE_MOUTH + self._gap / DT
        pushing = there.any() and room and clear and self._unclog == 0
        self._pushed = self._pushed + 1 if pushing else 0
        if self._pushed < PUSHED_TICKS and state.tick - self._stuck_at < STUCK_TICKS:
            return False
        self._pushed, self._stuck_at = 0, int(state.tick)
        return True

    def _choose_plan(self, state, x: float, y: float) -> None:
        """At home shooting the balls on our side while that pays, else outside passing more of them
        there. The times are those of a pickup: what is taken in then drops into the hub a trip
        through the robot and a flight later."""
        self.now = hub = shifts.hub(state.match, self._side)
        flight = self._flight(x, y)
        lead = self._way + flight
        self._home = home = self._way_home(x, y)
        self._opens = self._until_open(flight)
        if self._ticks % REPLAN_TICKS == 0:
            on_floor = (state.fuel_state == 0) & (state.fuel_pos[:, 2] < 0.3)
            self.in_zone = int((on_floor & (self.goals.depth(state.fuel_pos[:, 0])
                                            < self.goals.line)).sum())  # fmt: skip
            self._stock = self.goals.stock(state, self._avoided(state))
        to_end = shifts.END - float(state.match.elapsed)
        last = hub.on and hub.left > to_end - 1.0
        closes = hub.left - self._way if last else hub.left + shifts.GRACE - lead
        self._none_left = 0 if self._stock else self._none_left + 1
        left, stock = closes - home, self._stock
        if self.plan is Plan.SCORE:
            if hub.on:
                stay = self._none_left < NONE_LEFT_TICKS and closes > 0.0
            else:
                still = self._counts(state, x, y, self._way + EARLY_S)
                late = max(OUT_AND_BACK, home + LINE_UP_S + CHANGE_BACK_S)
                stay = stock > 0 and (still or self._opens < late)
            stay |= (self._held > 0 and not self._stuck) or to_end < OUT_AND_BACK
        elif hub.on:
            stay = stock > 0 and left > 0.0
            stay &= stock >= ENOUGH or left < LINE_UP_S + EACH_S * (stock + 1) or self.plan is None
        else:
            stay = stock > 0 and self._opens < (home + LINE_UP_S if home else OUT_AND_BACK)
        plan = Plan.SCORE if stay else Plan.PASS
        if plan is not self.plan:
            self.plan = plan
            self.goal = self.beyond = self.path = None

    def _play_without_intake(self, state, x: float, y: float) -> None:
        """Shoot what is inside, then keep out of the way: nothing more can be taken in. Defending
        brought fouls and nothing else."""
        self.now = shifts.hub(state.match, self._side)
        self._home, self._opens = self._way_home(x, y), self._until_open(self._flight(x, y))
        left = self._held and not self._stuck and self._opens < OUT_AND_BACK
        plan = Plan.SCORE if left else Plan.PARK
        if plan is not self.plan or Kind.PICKUP in (g.kind for g in (self.goal, self.beyond) if g):
            self.plan = plan
            self.goal = self.beyond = self.path = self._way_there = self._park = None
        if plan is Plan.PARK and self._park is None:
            self._park = self.goal = self.beyond = self.goals.park((x, y))

    def _until_open(self, flight: float) -> float:
        hub, way = self.now, min(self._way, self._quick)
        return 0.0 if hub.on else max(hub.left - way - flight, 0.0)

    def _waiting(self) -> bool:
        """Whether it is too early for the first ball at home."""
        at_ball = self.goal is not None and self.goal.kind is Kind.PICKUP
        waits = at_ball and not self._held and self._opens > APPROACH_S + DT
        return self.plan is Plan.SCORE and waits and self._opens < OUT_AND_BACK

    def _standoff(self, x: float, y: float) -> float:
        """How far it still drives while it waits."""
        return max(self.goal.distance(x, y) - STANDOFF, 0.0)

    def _avoided(self, state) -> list[tuple[float, float]]:
        return [xy for t, xy in self._avoid if state.tick - t < 250]

    def _ahead(self, after: float) -> tuple[float, float]:
        """Where the path has the robot `after` s from now."""
        p = self.path
        if p is None or self._backing or after <= 0.0:
            return self._now
        k = int(np.argmin(np.hypot(*(p.xy[:15] - self._now).T)))
        pace = np.maximum(0.5 * (p.v[k + 1 :] + p.v[k:-1]), 0.3)
        at = np.concatenate(([0.0], np.cumsum(np.diff(p.s[k:]) / pace)))
        return tuple(float(np.interp(after, at, p.xy[k:, c])) for c in (0, 1))

    def _flight(self, x: float, y: float, vel=(0.0, 0.0)) -> float:
        """Seconds from the muzzle into our hub."""
        return aiming.shot(self.config, (x, y, self._z, self._yaw), (*vel, 0.0), self._hub,
                           robot=self.robot).flight  # fmt: skip

    def _counts(self, state, x: float, y: float, after: float, vel=(0.0, 0.0)) -> bool:
        return shifts.pays(state.match, self._side, after + self._flight(x, y, vel))

    def _useful(self, state, after: float) -> bool:
        """Whether a ball that reaches the muzzle `after` s from now can be launched from where the
        robot is by then, to score or as a pass that somebody still gets to shoot."""
        to_end = shifts.END - float(state.match.elapsed)
        x, y = self._ahead(after)
        if after >= to_end:
            return False
        home = self.goals.may_launch(x, y, math.pi / 4)
        if not home and (to_end - after <= LAST_PASS or not self.goals.can_pass(x, y)):
            return False
        step = np.subtract(self._ahead(after + 0.1), (x, y)) / 0.1
        pace = float(np.hypot(*step))
        way = step / max(pace, 1e-6)
        to = self._hub if home else (*self.goals.landing(x, y), self._floor)
        yaw = math.atan2(way[1], way[0]) if pace > 0.1 else self._yaw
        _, shot = fastest_shot(self.config, (x, y, self._z, yaw), way, pace, to, not home,
                               self.robot)  # fmt: skip
        return shot.ok and (not home or shifts.pays(state.match, self._side, after + shot.flight))

    def _point(self, state, x: float, y: float, yaw: float) -> None:
        """Turn the turret to where the next ball can be launched at from where it will be ready,
        and take balls in only where they can be launched. A ball at the muzzle leaves wherever the
        turret points, so close to that time what counts is where the robot is."""
        wait = max((self._due - state.tick) * DT, 0.0) if self._held else self._way
        g, early = self.goals, max(self._way - self._quick, 0.0)
        if self._ticks % REPLAN_TICKS == 0:
            ready = max(wait + self._held * self._gap, self._way) if self._held else self._way
            soonest = (self._way if self._unknown else ready) - early
            self._collect = not self._broken and all(
                self._useful(state, t) for t in np.linspace(soonest, ready + LATE_S, 5)
            )
            place = self._ahead(wait)
            if g.may_launch(*place, math.pi / 4):
                self._at_hub = self._counts(state, *place, wait)
            elif g.can_pass(*place):
                self._at_hub = False
        if self._held:  # one that a jam lets go leaves at once
            wait = max((max(self._aboard[0] + (self._way - early) / DT,
                            self._last_shot + self._gap / DT) - state.tick) * DT, 0.0)  # fmt: skip
        if self._unknown:
            wait = 0.0
        if self._held and wait < SWING_S:
            vel = tuple(float(v) for v in state.robot_vel[self.robot, :2])
            self._at_hub = g.may_launch(x, y, yaw) and (
                self._counts(state, x, y, wait, vel) or g.landing(x, y) is None)  # fmt: skip
        self._aim = self.hub_xy if self._at_hub else g.pass_aim(x, y)
        self._fire = bool(self._held and self._may_fire(state))

    def _across_a_mouth(self, x: float, y: float, yaw: float) -> bool:
        """Crosswise in front of a trench: too narrow to turn in, and no way through like that."""
        near, inside = (self.field.trench_at(x, y, margin) for margin in (0.3, 0.0))
        return near and not inside and abs(math.cos(yaw)) < 0.7

    def _way_home(self, x: float, y: float) -> float:
        i, j = self.field.cell(x, y)
        return float(self.goals.to_zone[i, j]) / CRUISE if self.goals.depth(x) > self.goals.line \
            else 0.0  # fmt: skip

    def _reached(self, state, x: float, y: float) -> bool:
        g, d = self.goal, self.goal.distance(x, y)
        if g.face is None:
            return d <= REACHED_M
        left = np.hypot(state.fuel_pos[:, 0] - g.ball[0], state.fuel_pos[:, 1] - g.ball[1]) < 0.2
        return d <= AT_WALL or (d < 0.7 and not (left & (state.fuel_state == 0)).any())

    def _track(self, state) -> None:
        """The balls on their way through. One that is due and may leave but does not is stuck; the
        next one pushes it free."""
        held, now = int(state.robot_hopper[self.robot]), int(state.tick)
        way = round(self._way / DT)
        if state.robot_shot_exit[self.robot]:
            alone = now - self._last_shot > 1.3 * self._gap / DT
            if self._aboard and alone and not self._waited and self._last_shot < self._aboard[0]:
                self._ways.append((now - self._aboard[0]) * DT)
                self._way = float(np.median(self._ways))
            self._last_shot, self._aboard, self._stuck = now, self._aboard[1:], False
            self._unknown = max(self._unknown - 1, 0)
            self._waited = False
            if self._shot_at_hub:
                self._last_score = now
            else:
                self._last_pass = now
        if held > len(self._aboard) and self._stuck:
            self._stuck, self._freed = False, now + way
        self._held = held
        self._aboard = self._aboard[:held] + [now] * (held - len(self._aboard))
        gap = round(self._gap / DT)
        self._due = held and max(self._aboard[0] + way, self._last_shot + gap, self._freed)
        due = held and now > self._due and not self._stuck
        self._waited |= bool(due and not self._fire)
        self._shot_at_hub = self._at_hub
        may = due and self._fire
        self._overdue = self._overdue + 1 if may else (self._overdue if due else 0)
        jammed = self._overdue >= JAMMED_TICKS or (due and now > self._due + NOT_COMING_TICKS)
        if jammed or not self._stuck:
            self._stuck_at = now
        if jammed:
            self._stuck, self._overdue = True, 0
            self._unclog = UNCLOG_TICKS if held > self._full and not self._clears_itself else 0

    def _advance(self, state, reached: bool, why: str) -> None:
        self.changes.append(GoalChange(int(state.tick), self.goal, reached, why))
        self.goal, self.beyond = self.beyond, None
        self.path = None

    @property
    def _settling(self) -> bool:
        """While a person drives, and long enough after for self-driving to start on the plan
        shown."""
        return self._preview or self._ticks <= SETTLE_TICKS

    def _pick(self, start, heading, state, robots, dist, keep=None, stay=STAY) -> Goal | None:
        if stay >= 1.0 and keep.kind is Kind.SCORE:
            return keep
        avoid = self._avoided(state)
        if self._broken:
            return self.goals.score(start, heading, robots, dist, avoid, keep)
        auto = int(state.match.match_state) == 1
        ball = self.goals.pickup(start, heading, state, robots, dist, self.plan, auto, avoid,
                                 keep, stay)  # fmt: skip
        return ball or self.goals.score(start, heading, robots, dist, avoid, keep)

    def _choose(self, n: int, start, heading, state, robots, dist, keep) -> Goal | None:
        """The goal, or with `n` 1 the next. A person may drive anywhere for a moment: while one
        does, and just after, what was chosen stays until something else has been better all along
        for a while."""
        best = self._pick(start, heading, state, robots, dist, keep,
                          HELD if self._settling else STAY)  # fmt: skip
        if keep is None or not self._settling or (best is not None and best.same(keep)):
            self._tempted[n] = None
            return best
        now = int(state.tick)
        since = self._tempted[n]
        self._tempted[n] = now if since is None else since
        if now - self._tempted[n] < HOLD_TICKS:
            held = self._pick(start, heading, state, robots, dist, keep, 1.0)
            if held is not None and held.same(keep):
                return held
        self._tempted[n] = None
        return best

    def _plan(self, state, x, y, vx, vy, robots) -> None:
        f = self.field
        x, y = self._begin(x, y, vx, robots)
        robots = robots[:, [0, 1, 3, 4]]
        cost = f.with_robots(robots, x, y)
        speed = math.hypot(vx, vy)
        fuel = state.fuel_pos[:, :2]
        if self.stop is not None:
            self._plan_to_point(x, y, vx, vy, robots, cost)
            return
        self._keep_on_ball(state, fuel)
        if self.goal is not None and self.goal.kind is Kind.PICKUP:
            d = self.goal.distance(x, y)
            left = np.hypot(*(fuel - self.goal.ball).T) < 0.6
            gone = d > 2.0 and not (left & (state.fuel_state == 0)).any()
            theirs = min((self.goal.distance(*r[:2]) for r in robots), default=9.0)
            if gone or (theirs < TAKEN and d > 0.6):
                self._avoid.append((state.tick, self.goal.xy))
                self._advance(state, False, "its balls are gone" if gone else "a robot has it")
                self.goal = self.beyond = None
        if self.goal is None or self._preview:
            heading = np.array((vx, vy)) / speed if speed > 0.5 else None
            here, old = f.distances(x, y, cost), self.goal
            self.goal = self._choose(0, (x, y), heading, state, robots, here, old)
            if self.goal is None:
                return
            if not self.goal.same(old):
                self.beyond = self._way_there = self._start = self._tempted[1] = None
        yaw = float(state.robot_pose[self.robot, 2])
        leaving = self.plan is Plan.PASS and self._held and self.goals.bumpers_in_zone(x, yaw)
        if self.goals.rim is not None and leaving:
            cost = cost + self.goals.rim.price
        if self._way_there is not None:
            cost = f.keep_to(self._from_here(x, y), cost, OTHER_WAY[self._settling])
        to_goal = f.distances(*self.goal.xy, cost)
        near = self.goal.distance(x, y)
        settled = self.beyond is not None and near < 1.2
        if not settled and (self.beyond is None or self._ticks % (5 * REPLAN_TICKS) == 0):
            back = f.descend(to_goal, x, y)
            tail = back[-1] - back[max(len(back) - 9, 0)]
            n = float(np.hypot(*tail))
            arriving = tail / n if n > 1e-6 else None
            old = self.beyond
            self.beyond = self._choose(1, self.goal.xy, arriving, state, robots, to_goal, old)
            if not self.beyond.same(old):
                self._turn = None
        self._grids = to_goal, f.distances(*self.beyond.xy, cost)
        self.path = self._route(state, x, y, vx, vy, robots)
        self._turn, self._start, self._way_there = self.path.turn, self.path.start, self.path.xy

    def _from_here(self, x: float, y: float) -> np.ndarray:
        """The points of the last path from where the robot is now, off it or not."""
        way = self._way_there
        k = int(np.argmin(np.hypot(*(way[:BESIDE_IT] - (x, y)).T)))
        joins = way[min(k + 5, len(way) - 1)]
        return np.concatenate((np.linspace((x, y), joins, 10), way[k:]))

    def _begin(self, x, y, vx, robots) -> tuple[float, float]:
        """Where the path starts: at the robot, or beside the bump it is on."""
        side = self._off_bump(x, y, vx, robots)
        if side:
            spans = self.field.bump_spans
            span = next(b for b in spans if b[0] - 0.1 < x < b[2] + 0.1 and b[1] < y < b[3])
            x = span[2] + 0.6 if side > 0.0 else span[0] - 0.6
        return x, y

    def _route(self, state, x, y, vx, vy, robots) -> Path:
        return make_path(self.field, (x, y), (vx, vy), self.goal.xy, self.beyond.xy, *self._grids,
                         lambda p, s, via: self._caps(p, state), TOLERANCE,
                         robots[np.hypot(robots[:, 2], robots[:, 3]) < 0.5, :2],
                         swing=self._ticks > SETTLE_TICKS, turn=self._turn,
                         start=self._start)  # fmt: skip

    def _plan_to_point(self, x, y, vx, vy, robots, cost) -> None:
        f, stop = self.field, self.stop
        end = np.array(stop.xy)
        if stop.distance(x, y) < DOCK:
            self.path = straight((x, y), stop.xy, DOCK_SPEED)
            return
        to_goal = f.distances(*stop.xy, cost)
        p = make_path(f, (x, y), (vx, vy), stop.xy, stop.xy, to_goal, to_goal,
                      lambda p, s, via: self._field_caps(p, self._yaw), TOLERANCE,
                      robots[np.hypot(robots[:, 2], robots[:, 3]) < 0.5, :2],
                      swing=self._ticks > SETTLE_TICKS)  # fmt: skip
        if np.hypot(*(p.xy[-1] - end)) < DOCK:
            p.v = np.minimum(p.v, np.sqrt(2.0 * 0.5 * ACCEL * np.maximum(p.s[-1] - p.s, 0.0)))
        self.path = p

    def _dock(self, x, y, yaw, robots) -> Drive:
        """Straight onto the point and at rest there, past a robot that stands by it if there is
        room and waiting for any other in the way. The look-ahead weighs centimetres too little to
        end on the spot."""
        ex, ey = self.stop.x - x, self.stop.y - y
        face = None if self.point is None else self.heading
        turn = 0.0 if face is None else math.remainder(face - yaw, math.tau)
        d = math.hypot(ex, ey)
        v = 0.0 if d < DOCK_STILL else min(DOCK_GAIN * d, DOCK_SPEED) / d
        to = robots[:, :2] - (x, y)
        ahead = (np.hypot(*to.T) < IN_THE_WAY) & (to @ (ex, ey) > 0.0)
        stands = np.hypot(*robots[:, 3:5].T) < STANDS
        beside = stands & (np.hypot(*(robots[:, :2] - self.stop.xy).T) < IN_THE_WAY)
        if (ahead | beside).any() and v > 0.0:
            stand = stands[ahead].all()
            way = way_in(robots, (x, y, yaw), self.stop.xy, face) if stand else None
            if way is not None:
                turn = math.remainder(way - yaw, math.tau)
            elif stand and room_beside(robots, *self.stop.xy, face):
                back = self._back_from(x, y, robots)
                if back is not None:
                    return Drive(*back)
            go = way is not None and abs(turn) < SQUARED
            v = min(v, BESIDE_IT_SPEED / d) if go else 0.0
        spin = 0.0 if abs(turn) < DOCK_STILL / 2 else max(-2.0, min(2.0, DOCK_TURN * turn))
        return Drive(v * ex, v * ey, spin)

    def _back_from(self, x, y, robots) -> tuple[float, float] | None:
        """The velocity away from the nearest robot, None where that is not clear."""
        off = (x, y) - robots[:, :2]
        gaps = np.hypot(*off.T)
        k = int(np.argmin(gaps))
        way = off[k] / max(gaps[k], 1e-6)
        to = np.array((x, y)) + 0.3 * way
        others = np.delete(robots[:, :2], k, axis=0)
        if self.field.clearance(*to) < STAND or (np.hypot(*(others - to).T) < 1.5).any():
            return None
        return tuple(float(u) for u in MAKE_ROOM_SPEED * way)

    def _keep_on_ball(self, state, fuel) -> None:
        g = self.goal
        if g is None or g.kind is not Kind.PICKUP or g.face is not None:
            return
        gap = np.hypot(fuel[:, 0] - g.x, fuel[:, 1] - g.y)
        gap[state.fuel_state != 0] = np.inf
        if int(state.match.match_state) == 1:
            gap[~self.goals.on_our_half(fuel[:, 0])] = np.inf
        k = int(np.argmin(gap))
        at = float(fuel[k, 0]), float(fuel[k, 1])
        follow = self.plan is Plan.SCORE or self.goals.can_pass(*at)
        if gap[k] < 0.4 and self.field.clearance(*at) > 0.6 and follow:
            self.goal = replace(g, x=at[0], y=at[1], ball=at)

    def _caps(self, pts: np.ndarray, state) -> np.ndarray:
        cap = self._field_caps(pts, float(state.robot_pose[self.robot, 2]))
        for g in (self.goal, self.beyond):
            if g.kind is Kind.PICKUP:
                gap = np.hypot(pts[:, 0] - g.x, pts[:, 1] - g.y)
                cap[gap < 0.9] = np.minimum(cap[gap < 0.9], PICKUP_SPEED)
                if g.face is not None:
                    cap[gap < 0.4] = np.minimum(cap[gap < 0.4], WALL_SPEED)
        if self._held and state.tick > self._due - SOON:
            self._slow_to_shoot(pts, cap)
        return cap

    def _slow_to_shoot(self, pts: np.ndarray, cap: np.ndarray) -> None:
        """Caps the speed at what the ball about to leave can be launched at."""
        home, yaw = self._at_hub, self._yaw
        landing = None if home else self.goals.landing(*self._now)
        if not home and landing is None:
            return
        to = self._hub if home else (*landing, self._floor)
        ways = np.gradient(pts, axis=0)
        ways /= np.maximum(np.hypot(*ways.T), 1e-6)[:, None]
        near = np.hypot(*(pts - self._now).T) < SHOOTS_WITHIN
        for k in np.flatnonzero(near):
            if home and not self.goals.may_launch(*pts[k], yaw):
                continue
            speed, shot = fastest_shot(
                self.config, (*pts[k], self._z, yaw), ways[k], cap[k], to, not home, self.robot
            )
            if shot.ok:
                cap[k] = speed

    def _field_caps(self, pts: np.ndarray, yaw: float) -> np.ndarray:
        cap = np.full(len(pts), TOP_SPEED)
        room = self.field.solid_clearances(pts)
        open_ = ~self.field.in_trench(pts, 0.3)
        beside = np.maximum(BESIDE_SPEED + 6.0 * (room - 0.55), BESIDE_SPEED)
        cap[open_] = np.minimum(cap[open_], beside[open_])
        for x0, _, x1, _ in self.field.trenches:
            inside = (pts[:, 0] > x0 - 0.3) & (pts[:, 0] < x1 + 0.3)
            cap[inside] = np.minimum(cap[inside], TRENCH_SPEED)
            mouth = (pts[:, 0] > x0 - 0.9) & (pts[:, 0] < x1 + 0.9)
            turn = abs(math.sin(yaw))
            if turn > 0.2 and not self.field.trench_at(*self._now, 0.0):
                mouth &= np.hypot(*(pts - self._now).T) < TURNS_WITHIN
                cap[mouth] = np.minimum(cap[mouth], BESIDE_SPEED)
        return cap

    def _follow(self, state, x, y, yaw, robots) -> Drive:
        i = self.robot
        p, vel = self._straight_in(x, y, yaw) or self.path, state.robot_vel[i, [0, 1, 5]]
        if self._waiting():
            p = replace(p, v=np.minimum(p.v, self._standoff(x, y) / (self._opens - APPROACH_S)))
        vel = vel.astype(float)
        last = self._sent
        shoot = self._fire if self._holds else self._collect
        if self._backing:
            self._backing -= 1
            spin = 0.0
            if self._from_behind_posts(x, y) is not None:
                spin = -3.0 * math.remainder(yaw, math.pi / 2.0)
            return Drive(*(float(c) for c in BACK_OUT_SPEED * self._way_out), spin, shoot=shoot)
        side = self._off_bump(x, y, vel[0], robots)
        if side:
            return Drive(side * LEAVE_BUMP, self._clear_of_ends(x, y), 0.0, shoot=shoot)

        soon = x + vel[0] * REACT_S, y + vel[1] * REACT_S
        k = int(np.argmin(np.hypot(*(p.xy[:15] - soon).T)))
        want = np.array([self._wanted(p, k, t, yaw) for t in (0.2, 0.32, 0.44)])
        self._commit_turn(want[:, 2], yaw, last[2])
        n = min(k + 1, len(p.xy) - 1)
        tx, ty = (p.xy[n] - p.xy[n - 1]) / max(p.s[n] - p.s[n - 1], 1e-6)
        off = (p.xy[k, 0] - soon[0]) * -ty + (p.xy[k, 1] - soon[1]) * tx
        v, fix = float(np.interp(p.s[k] + 0.1, p.s, p.v)), max(-1.0, min(1.0, 3.0 * off))
        spin = max(-TURN_RATE, min(TURN_RATE, 6.0 * math.remainder(want[0, 2] - yaw, math.tau)))
        base = np.array((tx * v - ty * fix, ty * v + tx * fix, spin))
        cands = candidates(base, last, self.config.robot_params.max_vel)
        best = choose(cands, want, self._wheels, np.array((x, y, yaw)), vel, last,
                      self.field.near, OUTLINE, robots)  # fmt: skip
        return Drive(*(float(c) for c in cands[best]), shoot=shoot)

    def _straight_in(self, x: float, y: float, yaw: float) -> Path | None:
        """The last stretch to a ball against a wall. A path that comes back out rounds off its
        far end and never gets there."""
        g = self.goal
        d = g.distance(x, y)
        if g.face is None or d > 0.8 or abs(math.remainder(g.face - yaw, math.tau)) > 0.5:
            return None
        s = np.linspace(0.0, max(d, 0.05), 8)
        way = (g.x - x) / max(d, 1e-6), (g.y - y) / max(d, 1e-6)
        return Path(np.array((x, y)) + s[:, None] * way, s, np.full(8, WALL_SPEED), 7)

    @staticmethod
    def _commit_turn(headings: np.ndarray, yaw: float, turning: float) -> None:
        """Facing nearly the opposite way, either turn is as short; without a side to keep to, the
        command flips every tick and the robot stands still."""
        off = np.array([math.remainder(h - yaw, math.tau) for h in headings])
        if np.abs(off).max() > ABOUT_FACE:
            side = math.copysign(1.0, turning if abs(turning) > 0.3 else off[0])
            far = np.abs(off) > ABOUT_FACE
            headings[far] = yaw + side * ABOUT_FACE

    def _wanted(self, p: Path, k: int, t: float, yaw: float) -> tuple:
        """Where the path has the robot `t` s from now: place, heading, way it goes, model step."""
        s = float(p.s[k])
        for _ in range(3):
            v = 0.5 * float(np.interp(s, p.s, p.v) + np.interp(p.s[k], p.s, p.v))
            s = float(p.s[k]) + v * max(t - REACT_S, 0.0)
        n = min(int(np.searchsorted(p.s, s)) + 1, len(p.xy) - 1)
        d = p.xy[n] - p.xy[n - 1]
        x, y = (float(np.interp(s, p.s, p.xy[:, c])) for c in (0, 1))
        way = math.atan2(d[1], d[0])
        weight = SQUARE_WEIGHT if self._square(p, k, x, y) else TURN_WEIGHT
        return x, y, self._heading(p, k, x, y, yaw), way, round(t / DT) - 1, weight

    def _off_bump(self, x: float, y: float, vx: float, robots) -> float:
        """Which way to drive straight off a bump the robot is on, 0 when it is on none: over it to
        the goal, back where it is already too far the other way, neither where a robot stands."""
        for x0, y0, x1, y1 in self.field.bump_spans:
            if x0 - 0.1 < x < x1 + 0.1 and y0 < y < y1:
                middle = 0.5 * (x0 + x1)
                past = x + 0.3 * vx - middle
                side = 1.0 if past > 0.0 else -1.0
                to = 0.0 if self.goal is None else math.copysign(1.0, self.goal.x - middle)
                if to * vx > 0.3:
                    side = to
                elif abs(past) < EITHER_SIDE:
                    side = self._leaving or to or side
                if self._perched >= PERCHED_TICKS:
                    # Only wheels on the side the centre lies on touch a ramp, and they push the
                    # robot off no other way, whoever stands there.
                    self._leaving = math.copysign(1.0, x - middle)
                    return self._leaving
                ahead = robots[np.abs(robots[:, 1] - y) < 0.8, 0] - x
                taken = [bool(((s * ahead > 0.0) & (s * ahead < 1.4)).any()) for s in (side, -side)]
                self._leaving = -side if taken[0] and not taken[1] else side
                return self._leaving
        self._leaving = 0.0
        return 0.0

    def _over_crest(self, x: float, yaw: float) -> bool:
        """Whether a crest reaches above the line between the wheels on either side of it by more
        than the belly's clearance: farther off it, all wheels drive."""
        reach = self.config.robot_params.module_offset * (abs(math.cos(yaw)) + abs(math.sin(yaw)))
        off = min(abs(x - 0.5 * (x0 + x1)) for x0, _, x1, _ in self.field.bump_spans)
        return off * off < reach * (reach - self._astride)

    def _hangs(self, over_crest: bool, on_bump: bool, speed: float) -> bool:
        """Whether the robot has come to rest on a sharp crest. It then hangs until it is off the
        bump."""
        if self._perched >= PERCHED_TICKS and on_bump:
            return True
        at_rest = self._sharp and over_crest and speed < BLOCKED_SPEED
        self._perched = self._perched + 1 if at_rest else 0
        return self._perched >= PERCHED_TICKS

    def _from_behind_posts(self, x: float, y: float) -> np.ndarray | None:
        """The way out from between a tower's posts and the wall, along the wall."""
        for x0, y0, x1, y1 in self.field.behind_posts:
            if x0 < x < x1 and y0 - HALF < y < y1 + HALF:
                return np.array((0.0, math.copysign(1.0, y - 0.5 * (y0 + y1))))
        return None

    def _off_bar(self, x: float, y: float) -> np.ndarray | None:
        """The way out of a depot for a robot that its bars stopped: at an angle to the front one,
        away from the side one, and straight out when that did not do."""
        for bx, by, hx, hy in self._bars:
            if abs(x - bx) < hx + HALF and abs(y - by) < hy + HALF:
                turn = ACROSS_BAR if self._aslant else 0.0
                out = math.copysign(math.cos(turn), self.field.length / 2.0 - bx)
                return np.array((out, math.copysign(math.sin(turn), by - y)))
        return None

    def _clear_of_ends(self, x: float, y: float) -> float:
        """Sideways speed that keeps a robot leaving a bump off the hub and the trench arm."""
        room = self.field.solid_clearance(x, y)
        if room > 0.7:
            return 0.0
        return 0.5 * float(np.sign(self.field.solid_clearance(x, y + 0.05) - room))

    def _may_fire(self, state) -> bool:
        """Whether a ball let go now does what it is meant to, from where the turret points, what
        the wheels turn at and how the robot moves: at our hub it is legal, drops in and scores;
        anywhere else it comes down on our side, clear of the hubs."""
        x, y, yaw = (float(v) for v in state.robot_pose[self.robot])
        muzzle, v = self._launch(state, x, y, yaw)
        if self._at_hub:
            if not self.goals.may_launch(x, y, yaw):
                return False
            hx, hy, hz = self._hub
            goes_in, after, _ = ballistics.opening_pass(muzzle, v, (hx, hy), hz, IN_THE_HUB)
            return goes_in and shifts.pays(state.match, self._side, after)
        if self.field.trench_at(x, y, MUZZLE):
            return False
        down = ballistics.descent_time(muzzle[2], v[2], self.config.shooting.handoff_z)
        if down is None:
            return False
        t = np.linspace(0.0, down, 40)[:, None]
        return self.goals.pass_lands(muzzle[:2] + v[:2] * t)

    def _launch(self, state, x: float, y: float, yaw: float) -> tuple[np.ndarray, np.ndarray]:
        """Where a ball let go now leaves from, and how fast. Moving sideways to where the turret
        aims makes it miss."""
        i, c = self.robot, self.config
        ox, oy, oz = c.launch(i).turret_offset
        azimuth = yaw + float(state.robot_turret[i])
        r = c.launch(i).muzzle_radius
        muzzle = np.array((
            x + math.cos(yaw) * ox - math.sin(yaw) * oy + r * math.cos(azimuth),
            y + math.sin(yaw) * ox + math.cos(yaw) * oy + r * math.sin(azimuth),
            float(state.robot_z[i]) + oz,
        ))  # fmt: skip
        spun = float(state.robot_flywheel_sp[i])
        reach = (spun - c.shooter.rpm_intercept) / c.shooter.rpm_per_m
        speed = ballistics.muzzle_speed(float(state.robot_flywheel_rpm[i].mean()), spun, reach,
                                        self._hub[2] - muzzle[2])  # fmt: skip
        v = ballistics.launch_velocity(azimuth, float(speed))
        v[:2] += state.robot_vel[i, :2]
        return muzzle, v

    def warm_up(self, state) -> None:
        field, robot = self.field, self.robot
        pilot = Pilot(self.config, field, robot)
        pilot.engaged = True
        pilot.refusal = lambda _state: ""
        pilot.drive(state)
        field.keep_to(np.array([pilot._now]), field.static, 0.0)
        field.clearance(*pilot._now)
        pilot.go_to(field.length / 2.0, field.width / 2.0)
        pilot.drive(state)
        boxed_in = np.array(((*pilot._now, 0.0, 0.0, 0.0),))
        way_out(field.near, boxed_in, state.robot_pose[robot].astype(float))

    def reset(self) -> None:
        pass

    def commanded(self, controls, state) -> None:
        pass

    def settle(self, state) -> None:
        pass

    def overlay(self, state) -> dict:
        return overlay(self, state)

    def doing(self, state) -> tuple[str, str]:
        """What the robot is doing and why, in plain words."""
        tick, left = int(state.tick), f"{math.ceil(self.now.left)} s"
        if self.now.on:
            why = f"hub on, {left} left"
        elif self._counts(state, *self._now, 0.0) and self.now.left > shifts.GRACE + 2.0:
            why = "hub just went off, these still count"
        else:
            why = f"hub off, back in {left}"
        if self._backing or self._shove:
            return "Getting unstuck", why
        if self.point is not None:
            return "Driving to the point from the dashboard", why
        if self._broken:
            shoots = self.plan is not Plan.PARK
            return f"Intake broken, {'shooting the balls inside' if shoots else 'parked'}", why
        if tick - max(self._last_score, self._last_pass) < SAID_TICKS:
            if self._last_score > self._last_pass:
                if shifts.pays(state.match, self._side, 0.0):
                    return "Scoring", why
            elif self.plan is Plan.PASS or self._held:
                return "Passing balls to our side", why
        if self.plan is Plan.PASS:
            if self._home == 0.0:
                return "Going out to pass balls to our side", why
            return "Collecting balls to pass to our side", why
        if self._home > 0.0:
            return "Going home to score the balls in our zone", why
        if self._opens > 0.0:
            return "Lining up on the balls in our zone", why
        if shifts.END - float(state.match.elapsed) < self._way + LATE_S:
            return "Shooting the last balls" if self._held else "Too late for more balls", why
        if self.goal is None or self.goal.kind is Kind.SCORE:
            return "Finishing the balls inside" if self._held else "Looking for balls", why
        return "Collecting balls in our zone to score", why

    def _square(self, p: Path, k: int, x, y) -> bool:
        ahead = p.xy[k : k + TRENCH_AHEAD]
        return self.field.trench_at(x, y, 0.75) or bool(self.field.in_trench(ahead, 0.3).any())

    def _heading(self, p: Path, k: int, x, y, yaw) -> float:
        """Face along the path; square to a trench, which is too narrow to turn in, either way
        round: backing through beats stopping to turn. Already crosswise in one, stay crosswise."""
        margin = LEFT_TRENCH if self._crosswise else 0.3
        self._crosswise = self.field.trench_at(*self._now, margin) and abs(math.cos(yaw)) < 0.7
        if self._crosswise:
            return math.copysign(math.pi / 2, math.sin(yaw))
        if self._square(p, k, x, y):
            return 0.0 if math.cos(yaw) >= 0.0 else math.pi
        if self.goal.face is not None and self.goal.distance(*self._now) < 1.2:
            return self.goal.face
        if self.goal.kind is Kind.PICKUP and 0.3 < self.goal.distance(x, y) < 1.6:
            return math.atan2(self.goal.y - y, self.goal.x - x)  # the intake sweeps up the ball
        n = int(np.argmin(np.hypot(p.xy[:, 0] - x, p.xy[:, 1] - y)))
        i, j = min(n + 1, len(p.xy) - 2), min(n + 5, len(p.xy) - 1)
        d = p.xy[j] - p.xy[i]
        if np.hypot(*d) <= 0.05:
            return yaw
        return math.atan2(d[1], d[0])
