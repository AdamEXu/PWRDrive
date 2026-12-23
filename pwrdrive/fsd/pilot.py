"""Self-driving for one robot: engages from where the robot is, keeps two goals ahead, follows the
path and holds the robot off what it would hit."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from pwrdrive.config.models import Config
from pwrdrive.core import ballistics
from pwrdrive.core.model import load_field

from . import shifts
from .field_map import FieldMap
from .goals import CRUISE, FULL, REACHED_M, UNLOAD, Goal, Goals, Kind, Plan
from .lookahead import OUTLINE, candidates, choose, steer, way_out
from .path import Path, make_path

DT = 0.02
REPLAN_TICKS = 5
TOP_SPEED = 3.0
TRENCH_SPEED = 2.4
BESIDE_SPEED = 1.0  # as close to a structure as the robot can turn
PICKUP_SPEED = 1.0  # above this the intake starts to bounce balls away
FIRING_SPEED = 0.75  # sideways to the hub; faster and the shots miss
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
SETTLE_TICKS = 50  # after engaging, turn back on the spot instead of swinging round
LEAVE_BUMP = 2.0  # m/s, enough to not hang on the crest
UPRIGHT = 0.8
WAY_THROUGH = 115  # ticks a ball takes from the intake to the muzzle
NEXT_BALL = 32  # ticks between two balls of a full robot
JAMMED_TICKS = 15  # that a ball due to leave has not left
UNCLOG_TICKS = 3  # one ball back out of the intake
FLIGHT_S = 1.2  # s a ball is in the air, about
LOAD_S = 5.0  # s kept for filling up before our hub comes back
OUT_AND_BACK = 12.0  # s below which leaving our zone for more balls is not worth it
LATE_S = 3.0  # s after that by which a ball fetched from outside may still arrive
ENOUGH = 4  # balls on our side that make the trip outside unnecessary for the first load
AT_WALL = 0.12  # m from its goal at which a robot up against a wall has arrived
WALL_SPEED = 0.6
TAKEN = 0.95  # m from its centre: a ball another robot is about to take or stands on
OUT_OF_THE_MOUTH = 26  # ticks a ball taken in needs before there is room for the next
PUSHED_TICKS = 20  # that a ball in front of the intake is not taken in after that
STUCK_TICKS = 200  # still jammed after this long: the ball that would push has no way in
SAID_TICKS = 75  # after a shot during which the robot is said to be shooting
SOON = 30  # ticks before a ball is due from which the robot moves at the firing speed


@dataclass(slots=True)
class Drive:
    vx: float = 0.0
    vy: float = 0.0
    omega: float = 0.0
    intake: bool = True
    shoot: bool = False
    extake: bool = False
    aim: tuple[float, float] | None = None  # where the turret points, None for our hub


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
        self.plan = Plan.SCORE
        self.now = shifts.Hub(True, 0.0)
        self._stock, self._last_pass, self._last_score = 0, -(10**9), -(10**9)
        self._ticks = 0
        self._slow = self._backing = self._shove = 0
        self._way_out = np.zeros(2)
        self._blocked_at: tuple[int, float, float] | None = None
        self._avoid: list[tuple[int, tuple[float, float]]] = []
        self._aboard: list[int] = []  # the tick each ball was taken in, the next to leave first
        self._stuck = self._fire = self._at_hub = self._shot_at_hub = False
        self._home, self._aim = 0.0, None
        self._pushed = 0
        self._stuck_at = 0
        self._last_shot = self._overdue = self._due = self._unclog = self._freed = 0
        self._unloading = False
        self._wheels, self._sent, self._yaw = np.zeros(4), np.zeros(3), 0.0
        self._now = (0.0, 0.0)
        opening = spec.hub_opening_center(alliance, self.config.shooting.hub_opening_z)
        self._hub = tuple(float(v) for v in opening)

    @property
    def hub_xy(self) -> tuple[float, float]:
        return self._hub[:2]

    def refusal(self, state) -> str:
        """Why self-driving cannot be engaged now, "" when it can."""
        if int(state.match.match_state) == 3:
            return "the match is over, the robot is disabled"
        if int(state.match.match_state) == 1 and self.config.match.strict_auto_lockout:
            return "strict AUTO: the robot runs its own routine"
        w, x, y, z = state.robot_quat[self.robot]
        if 1.0 - 2.0 * (x * x + y * y) < UPRIGHT:
            return "the robot has tipped over"
        return ""

    def engage(self, state) -> str:
        why = self.refusal(state)
        if why:
            self.why_off = why
            return why
        self.engaged, self.why_off = True, ""
        self.goal = self.beyond = self.path = None
        self.plan = Plan.SCORE
        self._ticks = self._slow = self._backing = self._shove = 0
        self._blocked_at = None
        self._avoid.clear()
        self._unloading = False
        self._wheels = np.zeros(4)
        self._sent = state.robot_last_controls[self.robot].astype(float)
        self._yaw = float(state.robot_pose[self.robot, 2])
        return ""

    def disengage(self, why: str = "off") -> None:
        self.engaged, self.why_off = False, why
        self.goal = self.beyond = self.path = None

    def _others(self, state) -> np.ndarray:
        keep = np.arange(len(state.robot_pose)) != self.robot
        seen = state.robot_pose[keep], state.robot_vel[keep, :2]
        return np.column_stack(seen).astype(float)

    def drive(self, state) -> Drive:
        """The command for this tick. Call once per tick while engaged."""
        # The state echoes the command the wheels have acted on, which is the one before `_sent`.
        steer(self._wheels, state.robot_last_controls[self.robot].astype(float), self._yaw)
        self._yaw = float(state.robot_pose[self.robot, 2])
        out = self._decide(state)
        self._sent = np.array((out.vx, out.vy, out.omega))
        return out

    def _decide(self, state) -> Drive:
        why = self.refusal(state)
        if why:
            self.disengage(why)
            return Drive(intake=False)
        x, y, yaw = (float(v) for v in state.robot_pose[self.robot])
        self._now = x, y
        self._choose_plan(state, x, y, yaw)
        vx, vy = (float(v) for v in state.robot_vel[self.robot, :2])
        speed = math.hypot(vx, vy)
        robots = self._others(state)
        if self._shove:
            self._shove -= 1
            robots = robots[:0]
        if self.goal is not None and self._reached(state, x, y):
            self._advance(state, True, "")
        self._switch(state)
        self._slow = self._slow + 1 if speed < BLOCKED_SPEED else 0
        if self._slow * DT >= BLOCKED_S and self.goal is not None:
            self._avoid.append((state.tick, self.goal.xy))
            self._advance(state, False, "blocked")
            self.goal = self.beyond = None
            self._slow = 0
            again, self._blocked_at = self._blocked_at, (int(state.tick), x, y)
            way = way_out(self.field.near, robots, np.array((x, y, yaw)))
            if again and state.tick - again[0] < 150 and math.dist(again[1:], (x, y)) < 0.3:
                self._shove = SHOVE_TICKS
            elif way is not None:
                self._way_out, self._backing = way, BACK_OUT_TICKS
        if self.path is None or self.goal is None or self._ticks % REPLAN_TICKS == 0:
            self._plan(state, x, y, vx, vy, robots)
        self._ticks += 1
        if self.path is None:
            return Drive(aim=self._aim)
        out = self._follow(state, x, y, yaw, robots)
        out.aim = self._aim
        if self._mouth_blocked(state, x, y, yaw):
            self._unclog = UNCLOG_TICKS
        out.extake, self._unclog = self._unclog > 0, max(self._unclog - 1, 0)
        return out

    def _mouth_blocked(self, state, x, y, yaw) -> bool:
        """A ball stuck in the intake itself keeps the next one out: the robot pushes that one
        along with room left inside, or stays jammed. Nothing helps then but to spit the stuck one
        out."""
        i = self.robot
        held = int(state.robot_hopper[i])
        dx, dy = state.fuel_pos[:, 0] - x, state.fuel_pos[:, 1] - y
        c, s = math.cos(yaw), math.sin(yaw)
        ahead, aside = c * dx + s * dy, c * dy - s * dx
        there = (state.fuel_state == 0) & (ahead > 0.4) & (ahead < 0.6) & (np.abs(aside) < 0.25)
        room = 0 < held < FULL or (held and self._stuck)
        clear = held == 0 or state.tick - self._aboard[-1] > OUT_OF_THE_MOUTH
        pushing = there.any() and room and clear and self._unclog == 0
        self._pushed = self._pushed + 1 if pushing else 0
        if self._pushed < PUSHED_TICKS and state.tick - self._stuck_at < STUCK_TICKS:
            return False
        self._pushed, self._stuck_at = 0, int(state.tick)
        return True

    def _choose_plan(self, state, x: float, y: float, yaw: float) -> None:
        """Score while our hub pays, pass while it does not, and be home and full when it comes
        back. Whatever the plan, the turret looks at our hub only while a launch at it is legal or
        the robot is on its way home to make one."""
        if self._ticks % REPLAN_TICKS == 0:
            self._stock = self.goals.stock(state)
        self.now = hub = shifts.hub(state.match, self._side)
        self._home = home = self._way_home(x, y)
        if hub.on:
            last = hub.left > shifts.END - float(state.match.elapsed) - 1.0
            late = hub.left + shifts.GRACE - FLIGHT_S < home
            plan = Plan.PASS if late and not last else Plan.SCORE
        else:
            soon = hub.left < (home + LOAD_S if home else OUT_AND_BACK)
            plan = Plan.LOAD if soon or self.plan is Plan.LOAD else Plan.PASS
        if plan is not self.plan:
            self.plan, self._unloading = plan, False
            self.goal = self.beyond = self.path = None
        self._at_hub = plan is not Plan.PASS or self.goals.bumpers_in_zone(x, yaw)
        if self._at_hub:
            self._aim = self._hub[:2]
        else:
            vx, vy = (float(v) for v in state.robot_vel[self.robot, :2])
            rise = self._hub[2] - self.config.shooting.turret_offset[2]
            self._aim = self.goals.pass_aim(x, y, vx, vy, rise)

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

    def _go_home(self) -> bool:
        """Whether a robot outside has to leave now for its balls to count."""
        return self.now.on and self.now.left + shifts.GRACE < self._home + UNLOAD + 1.0

    def _switch(self, state) -> None:
        """Between filling up and emptying. A ball stuck in the robot is only freed by the next
        one pushing it, so a jam sends it for one ball more than it holds."""
        held, now = int(state.robot_hopper[self.robot]), int(state.tick)
        if state.robot_shot_exit[self.robot]:
            self._last_shot, self._aboard, self._stuck = now, self._aboard[1:], False
        if held > len(self._aboard) and self._stuck:
            self._stuck, self._freed = False, now + WAY_THROUGH  # by then it is pushed out
            pushed = True
        else:
            pushed = False
        self._aboard = self._aboard[:held] + [now] * (held - len(self._aboard))
        self._due = held and max(
            self._aboard[0] + WAY_THROUGH, self._last_shot + NEXT_BALL, self._freed
        )
        due = held and now > self._due and not self._stuck
        self._fire = bool(held and self._may_fire(state))
        if state.robot_shot_exit[self.robot]:
            if self._shot_at_hub:
                self._last_score = now
            else:
                self._last_pass = now
        self._shot_at_hub = self._at_hub
        may = due and self._fire
        self._overdue = self._overdue + 1 if may else (self._overdue if due else 0)
        jammed = self._overdue >= JAMMED_TICKS
        if jammed or not self._stuck:
            self._stuck_at = now
        if jammed:
            self._stuck, self._overdue = True, 0
            self._unclog = UNCLOG_TICKS if held > FULL else 0
        full = pushed or (held >= FULL and not self._stuck)
        if self.plan is Plan.PASS:
            full = False
        elif held and self._home > 0.0:
            full |= self._go_home() or (self.plan is Plan.LOAD and self.now.left < self._home + 1.0)
        more = self.now.on and held < FULL and self._stock > 0 and self._home == 0.0
        if self._unloading and (held == 0 or jammed or more):
            self._unloading = False
            why = "jammed" if jammed else "empty"
        elif not self._unloading and full:
            self._unloading, why = True, "full"
        elif self.path is None and self.goal is not None:
            why = ""  # just moved on to a goal chosen before it was known what the last one gave
        else:
            return
        kind = Kind.SCORE if self._unloading else Kind.PICKUP
        if self.goal is not None and self.goal.kind is not kind:
            if why:
                self._advance(state, False, why)
            if self.goal is not None and self.goal.kind is not kind:
                self.goal = self.beyond = None

    def _advance(self, state, reached: bool, why: str) -> None:
        self.changes.append(GoalChange(int(state.tick), self.goal, reached, why))
        self.goal, self.beyond = self.beyond, None
        self.path = None

    def _pick(self, kind: Kind, start, heading, state, robots, dist) -> Goal | None:
        avoid = [xy for t, xy in self._avoid if state.tick - t < 250]
        if kind is Kind.PICKUP:
            auto = int(state.match.match_state) == 1
            need = 1 if self._stuck else max(FULL - int(state.robot_hopper[self.robot]), 1)
            if self._unloading:
                need = FULL
            budget = self.now.left + (shifts.GRACE if self.now.on else LATE_S + UNLOAD)
            if self.plan is Plan.LOAD and self._stock >= ENOUGH:
                budget = 0.0
            found = self.goals.pickup(
                start, heading, state, robots, dist, need, self.plan, budget, auto, avoid
            )
            if found is not None:
                return found
        return self.goals.score(start, heading, robots, dist, avoid)

    def _plan(self, state, x, y, vx, vy, robots) -> None:
        f = self.field
        side = self._off_bump(x, y, vx, robots)
        if side:
            span = next(b for b in f.bump_spans if b[0] - 0.1 < x < b[2] + 0.1 and b[1] < y < b[3])
            x = span[2] + 0.6 if side > 0.0 else span[0] - 0.6
        robots = robots[:, [0, 1, 3, 4]]
        cost = f.with_robots(robots, x, y)
        held = int(state.robot_hopper[self.robot])
        speed = math.hypot(vx, vy)
        fuel = state.fuel_pos[:, :2]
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
        if self.goal is None:
            kind = Kind.SCORE if self._unloading else Kind.PICKUP
            heading = np.array((vx, vy)) / speed if speed > 0.5 else None
            here = f.distances(x, y, cost)
            self.goal = self._pick(kind, (x, y), heading, state, robots, here)
            if self.goal is None:
                return
        to_goal = f.distances(*self.goal.xy, cost)
        near = self.goal.distance(x, y)
        settled = self.beyond is not None and near < 1.2
        if not settled and (self.beyond is None or self._ticks % (5 * REPLAN_TICKS) == 0):
            around = np.hypot(fuel[:, 0] - self.goal.x, fuel[:, 1] - self.goal.y) < 0.5
            fills = self._stuck or held + int((around & (state.fuel_state == 0)).sum()) >= FULL
            again = self.goal.kind is Kind.SCORE or not fills
            back = f.descend(to_goal, x, y)
            tail = back[-1] - back[max(len(back) - 9, 0)]
            n = float(np.hypot(*tail))
            arriving = tail / n if n > 1e-6 else None
            self.beyond = self._pick(Kind.PICKUP if again else Kind.SCORE, self.goal.xy, arriving,
                                     state, robots, to_goal)  # fmt: skip
        to_beyond = f.distances(*self.beyond.xy, cost)
        self.path = make_path(f, (x, y), (vx, vy), self.goal.xy, self.beyond.xy, to_goal, to_beyond,
                              lambda p, s, via: self._caps(p, state), TOLERANCE,
                              robots[np.hypot(robots[:, 2], robots[:, 3]) < 0.5, :2],
                              swing=self._ticks > SETTLE_TICKS)  # fmt: skip

    def _keep_on_ball(self, state, fuel) -> None:
        g = self.goal
        if g is None or g.kind is not Kind.PICKUP or g.face is not None:
            return
        gap = np.hypot(fuel[:, 0] - g.x, fuel[:, 1] - g.y)
        gap[state.fuel_state != 0] = np.inf
        if int(state.match.match_state) == 1:
            gap[~self.goals.on_our_half(fuel[:, 0])] = np.inf
        k = int(np.argmin(gap))
        if gap[k] < 0.4 and self.field.clearance(*(float(v) for v in fuel[k])) > 0.6:
            at = float(fuel[k, 0]), float(fuel[k, 1])
            self.goal = replace(g, x=at[0], y=at[1], ball=at)

    def _caps(self, pts: np.ndarray, state) -> np.ndarray:
        cap = np.full(len(pts), TOP_SPEED)
        for g in (self.goal, self.beyond):
            if g.kind is Kind.PICKUP:
                gap = np.hypot(pts[:, 0] - g.x, pts[:, 1] - g.y)
                cap[gap < 0.9] = PICKUP_SPEED
                if g.face is not None:
                    cap[gap < 0.4] = WALL_SPEED
        room = np.array([self.field.solid_clearance(*q) for q in pts])
        open_ = np.array([not self.field.trench_at(*q, 0.3) for q in pts])
        beside = np.maximum(BESIDE_SPEED + 6.0 * (room - 0.55), BESIDE_SPEED)
        cap[open_] = np.minimum(cap[open_], beside[open_])
        for x0, _, x1, _ in self.field.trenches:
            inside = (pts[:, 0] > x0 - 0.3) & (pts[:, 0] < x1 + 0.3)
            cap[inside] = np.minimum(cap[inside], TRENCH_SPEED)
            mouth = (pts[:, 0] > x0 - 0.9) & (pts[:, 0] < x1 + 0.9)
            turn = abs(math.sin(float(state.robot_pose[self.robot, 2])))
            if turn > 0.2 and not self.field.trench_at(*self._now, 0.0):
                cap[mouth] = np.minimum(cap[mouth], BESIDE_SPEED)
        pays = shifts.pays(state.match, self._side, FLIGHT_S)
        if pays and state.robot_hopper[self.robot] > 0 and state.tick > self._due - SOON:
            yaw = float(state.robot_pose[self.robot, 2])
            zone = np.array([self.goals.may_launch(*q, yaw) for q in pts])
            way = np.gradient(pts, axis=0)
            hub = np.array(self._hub[:2]) - pts
            cross = np.abs(way[:, 0] * hub[:, 1] - way[:, 1] * hub[:, 0])
            cross /= np.maximum(np.hypot(*way.T) * np.hypot(*hub.T), 1e-6)
            cap[zone] = np.minimum(cap[zone], FIRING_SPEED / np.maximum(cross[zone], 0.5))
        return cap

    def _follow(self, state, x, y, yaw, robots) -> Drive:
        i = self.robot
        p, vel = self._straight_in(x, y, yaw) or self.path, state.robot_vel[i, [0, 1, 5]]
        vel = vel.astype(float)
        last = self._sent
        shoot = self._fire
        if self._backing:
            self._backing -= 1
            return Drive(*(float(c) for c in BACK_OUT_SPEED * self._way_out), 0.0, True, shoot)
        side = self._off_bump(x, y, vel[0], robots)
        if side:
            return Drive(side * LEAVE_BUMP, self._clear_of_ends(x, y), 0.0, True, shoot)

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
        return Drive(*(float(c) for c in cands[best]), True, shoot)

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
        """Which way to drive straight off a bump the robot is on, 0 when it is on none: the nearer
        way unless a robot stands in it."""
        for x0, y0, x1, y1 in self.field.bump_spans:
            if x0 - 0.1 < x < x1 + 0.1 and y0 < y < y1:
                side = 1.0 if x + 0.3 * vx > 0.5 * (x0 + x1) else -1.0
                ahead = robots[np.abs(robots[:, 1] - y) < 0.8, 0] - x
                taken = [bool(((s * ahead > 0.0) & (s * ahead < 1.4)).any()) for s in (side, -side)]
                return -side if taken[0] and not taken[1] else side
        return 0.0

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
        if self.goals.bumpers_in_zone(x, yaw) or self.field.trench_at(x, y, 0.3):
            return False
        down = ballistics.descent_time(muzzle[2], v[2], self.config.shooting.handoff_z)
        t = np.linspace(0.0, down, 40)[:, None]
        return self.goals.pass_lands(muzzle[:2] + v[:2] * t)

    def _launch(self, state, x: float, y: float, yaw: float) -> tuple[np.ndarray, np.ndarray]:
        """Where a ball let go now leaves from, and how fast. Moving sideways to where the turret
        aims makes it miss."""
        i, c = self.robot, self.config
        ox, oy, oz = c.shooting.turret_offset
        azimuth = yaw + float(state.robot_turret[i])
        r = c.shooting.muzzle_radius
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

    def doing(self, state) -> tuple[str, str]:
        """What the robot is doing and why, in plain words."""
        tick, held = int(state.tick), int(state.robot_hopper[self.robot])
        left = f"{math.ceil(self.now.left)} s"
        balls = "1 ball" if held == 1 else f"{held} balls"
        if self.now.on:
            why = f"hub on, {left} left"
        elif shifts.pays(state.match, self._side, FLIGHT_S) and self._fire:
            why = "hub just went off, these still count"
        else:
            why = f"hub off, back in {left}"
        if self._backing or self._shove:
            return "Getting unstuck", why
        if self.plan is Plan.PASS:
            if tick - self._last_pass < SAID_TICKS:
                return "Passing balls to our side", why
            if self._home == 0.0:
                return "Going out to pass balls to our side", why
            return "Collecting balls to pass to our side", why
        if self.plan is Plan.SCORE and tick - self._last_score < SAID_TICKS:
            return "Scoring", why
        if self._unloading:
            if self._home > 0.0:
                return f"Taking {balls} to our zone", why
            return ("Lining up to score" if self.now.on else f"Waiting to score {balls}"), why
        if self.goal is None or self.goal.kind is Kind.SCORE:
            return ("Looking for balls" if self.now.on else f"Waiting to score {balls}"), why
        where = "in our zone " if self.goals.depth(self.goal.x) < self.goals.line else ""
        return f"Collecting balls {where}to score", why

    def _square(self, p: Path, k: int, x, y) -> bool:
        ahead = p.xy[k : k + TRENCH_AHEAD]
        return bool(self.field.trench_at(x, y, 0.75)) or any(
            self.field.trench_at(*q, 0.3) for q in ahead
        )

    def _heading(self, p: Path, k: int, x, y, yaw) -> float:
        """Face along the path; square to a trench, which is too narrow to turn in, either way
        round: backing through beats stopping to turn. Already crosswise in one, stay crosswise."""
        if self.field.trench_at(*self._now, 0.3) and abs(math.cos(yaw)) < 0.7:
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
