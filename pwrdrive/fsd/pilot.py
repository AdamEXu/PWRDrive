"""Self-driving for one robot: engages from where the robot is, keeps two goals ahead, follows the
path and holds the robot off what it would hit."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from pwrdrive.config.models import Config
from pwrdrive.core.model import load_field

from .field_map import HALF, REACH, FieldMap, away, clearance_at, njit
from .goals import REACHED_M, Goal, Goals, Kind
from .path import Path, make_path

DT = 0.02
REPLAN_TICKS = 5
TOP_SPEED = 3.0
TRENCH_SPEED = 2.4
PICKUP_SPEED = 1.5  # above about 1.1 m/s the intake starts to miss balls
FIRING_SPEED = 1.8
LOOKAHEAD_S = 0.12  # drivetrain lag
TURN_RATE = 5.0
STEER_LAG = 0.08  # s, measured: without it a robot turning at 5 rad/s drives 20 degrees off
TOLERANCE = 0.2  # m, how near the path passes the goal
BLOCKED_S = 0.8  # s below BLOCKED_SPEED before the goal is swapped
BLOCKED_SPEED = 0.2
TRENCH_AHEAD = 12  # path points
LEAVE_BUMP = 2.0  # m/s, enough to not hang on the crest
UPRIGHT = 0.8
JAMMED_TICKS = 130  # in our zone with balls aboard and none fired: longer than a ball's way through
UNCLOG_TICKS = 25

# Points of our outline checked against structures: bumper corners and sides, intake corners.
OUTLINE = np.array(
    [(HALF, HALF), (HALF, -HALF), (-HALF, HALF), (-HALF, -HALF), (HALF, 0.0), (-HALF, 0.0),
     (0.0, HALF), (0.0, -HALF), (REACH, 0.32), (REACH, -0.32)]
)  # fmt: skip


@njit
def _touches(rects, outline, x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    for k in range(outline.shape[0]):
        px = x + c * outline[k, 0] - s * outline[k, 1]
        py = y + s * outline[k, 0] + c * outline[k, 1]
        if clearance_at(rects, px, py) <= 0.02:
            return True
    return False


@njit
def _hold_off(rects, outline, x, y, yaw, vx, vy, w, robots):
    """The nearest velocity that can still stop short of structures and robots. It only takes
    away the part toward the obstacle, so the robot slides along instead of stopping."""
    c, s = math.cos(yaw), math.sin(yaw)
    for _ in range(4):
        for k in range(outline.shape[0]):
            ox = c * outline[k, 0] - s * outline[k, 1]
            oy = s * outline[k, 0] + c * outline[k, 1]
            d = clearance_at(rects, x + ox, y + oy)
            if d > 1.5:
                continue
            nx, ny = away(rects, x + ox, y + oy)
            toward = -((vx - w * oy) * nx + (vy + w * ox) * ny)
            room = d - 0.05
            limit = math.sqrt(2.0 * 3.0 * room) if room > 0.0 else -0.3
            if toward > limit:
                vx += nx * (toward - limit)
                vy += ny * (toward - limit)
        for r in range(robots.shape[0]):
            dx, dy = x - robots[r, 0], y - robots[r, 1]
            d = max(math.hypot(dx, dy), 1e-6)
            nx, ny = dx / d, dy / d
            room = d - 1.15
            theirs = max(robots[r, 2] * nx + robots[r, 3] * ny, 0.0)
            limit = max((math.sqrt(5.0 * room) if room > 0.0 else 0.0) - theirs,
                        0.0 if room > 0.4 else -0.8)  # fmt: skip
            toward = -(vx * nx + vy * ny)
            if toward > limit:
                vx += nx * (toward - limit)
                vy += ny * (toward - limit)
    return vx, vy


@dataclass(slots=True)
class Drive:
    vx: float = 0.0
    vy: float = 0.0
    omega: float = 0.0
    intake: bool = True
    shoot: bool = False
    extake: bool = False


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
        zone = load_field(self.config.field_file).alliance_zone(alliance)
        self.goals = Goals(self.field, zone, alliance == "red")
        self._ticks = 0
        self._slow = 0
        self._avoid: list[tuple[int, tuple[float, float]]] = []
        self._unfired = self._unclog = 0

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
        self._ticks = self._slow = 0
        self._avoid.clear()
        return ""

    def disengage(self, why: str = "off") -> None:
        self.engaged, self.why_off = False, why
        self.goal = self.beyond = self.path = None

    def _others(self, state) -> np.ndarray:
        keep = np.arange(len(state.robot_pose)) != self.robot
        seen = state.robot_pose[keep, :2], state.robot_vel[keep, :2]
        return np.column_stack(seen).astype(float)

    def drive(self, state) -> Drive:
        """The command for this tick. Call once per tick while engaged."""
        why = self.refusal(state)
        if why:
            self.disengage(why)
            return Drive(intake=False)
        x, y, yaw = (float(v) for v in state.robot_pose[self.robot])
        vx, vy = (float(v) for v in state.robot_vel[self.robot, :2])
        speed = math.hypot(vx, vy)
        robots = self._others(state)
        if self.goal is not None and self.goal.distance(x, y) <= REACHED_M:
            self._advance(state, True, "")
        self._slow = self._slow + 1 if speed < BLOCKED_SPEED else 0
        if self._slow * DT >= BLOCKED_S and self.goal is not None:
            self._avoid.append((state.tick, self.goal.xy))
            self._advance(state, False, "blocked")
            self.goal = self.beyond = None
            self._slow = 0
        if self.path is None or self.goal is None or self._ticks % REPLAN_TICKS == 0:
            self._plan(state, x, y, vx, vy, robots)
        self._ticks += 1
        out = self._follow(state, x, y, yaw, robots)
        out.extake = self._clear_jam(state, out.shoot)
        return out

    def _clear_jam(self, state, firing: bool) -> bool:
        if state.robot_shot_exit[self.robot] or state.robot_hopper[self.robot] == 0:
            self._unfired = 0
        elif firing:
            self._unfired += 1
        if self._unfired >= JAMMED_TICKS:
            self._unfired, self._unclog = 0, UNCLOG_TICKS
        self._unclog = max(self._unclog - 1, 0)
        return self._unclog > 0

    def _advance(self, state, reached: bool, why: str) -> None:
        self.changes.append(GoalChange(int(state.tick), self.goal, reached, why))
        self.goal, self.beyond = self.beyond, None
        self.path = None

    def _pick(self, kind: Kind, start, heading, state, robots, dist) -> Goal:
        avoid = [xy for t, xy in self._avoid if state.tick - t < 250]
        if kind is Kind.PICKUP:
            auto = int(state.match.match_state) == 1
            found = self.goals.pickup(start, heading, state, robots, dist, auto, avoid)
            if found is not None:
                return found
        return self.goals.score(start, heading, robots, dist, avoid)

    def _plan(self, state, x, y, vx, vy, robots) -> None:
        f = self.field
        cost = f.with_robots(robots, x, y)
        held = int(state.robot_hopper[self.robot])
        speed = math.hypot(vx, vy)
        fuel = state.fuel_pos[:, :2]
        if self.goal is not None and self.goal.kind is Kind.PICKUP:
            d = self.goal.distance(x, y)
            left = np.hypot(fuel[:, 0] - self.goal.x, fuel[:, 1] - self.goal.y) < 0.6
            if d > 2.0 and not (left & (state.fuel_state == 0)).any():
                self._advance(state, False, "its balls are gone")
                self.goal = self.beyond = None
        if self.goal is None:
            kind = Kind.SCORE if held >= 2 else Kind.PICKUP
            heading = np.array((vx, vy)) / speed if speed > 0.5 else None
            here = f.distances(x, y, cost)
            self.goal = self._pick(kind, (x, y), heading, state, robots, here)
        to_goal = f.distances(*self.goal.xy, cost)
        near = self.goal.distance(x, y)
        settled = self.beyond is not None and near < 1.2
        if not settled and (self.beyond is None or self._ticks % (5 * REPLAN_TICKS) == 0):
            empty = self.goal.kind is Kind.PICKUP and held == 0 and near < 1.0
            again = self.goal.kind is Kind.SCORE or empty
            back = f.descend(to_goal, x, y)
            tail = back[-1] - back[max(len(back) - 9, 0)]
            n = float(np.hypot(*tail))
            arriving = tail / n if n > 1e-6 else None
            self.beyond = self._pick(Kind.PICKUP if again else Kind.SCORE, self.goal.xy, arriving,
                                     state, robots, to_goal)  # fmt: skip
        to_beyond = f.distances(*self.beyond.xy, cost)
        self.path = make_path(f, (x, y), (vx, vy), self.goal.xy, self.beyond.xy, to_goal, to_beyond,
                              lambda p, s, via: self._caps(p, state), TOLERANCE)  # fmt: skip

    def _caps(self, pts: np.ndarray, state) -> np.ndarray:
        cap = np.full(len(pts), TOP_SPEED)
        for g in (self.goal, self.beyond):
            if g.kind is Kind.PICKUP:
                cap[np.hypot(pts[:, 0] - g.x, pts[:, 1] - g.y) < 0.9] = PICKUP_SPEED
        for x0, _, x1, _ in self.field.trenches:
            inside = (pts[:, 0] > x0 - 0.3) & (pts[:, 0] < x1 + 0.3)
            cap[inside] = np.minimum(cap[inside], TRENCH_SPEED)
        if state.robot_hopper[self.robot] > 0:
            zone = np.array([self.goals.in_zone(x) for x in pts[:, 0]])
            cap[zone] = np.minimum(cap[zone], FIRING_SPEED)
        return cap

    def _follow(self, state, x, y, yaw, robots) -> Drive:
        p = self.path
        speed = math.hypot(*(float(v) for v in state.robot_vel[self.robot, :2]))
        k = int(np.argmin(np.hypot(p.xy[:15, 0] - x, p.xy[:15, 1] - y)))
        ahead = p.s[k] + max(float(p.v[k]), 0.6) * LOOKAHEAD_S + 0.05
        at = lambda s, col: float(np.interp(s, p.s, col))  # noqa: E731
        v = at(ahead, p.v)
        ax, ay = at(ahead + 0.1, p.xy[:, 0]), at(ahead + 0.1, p.xy[:, 1])
        bx, by = at(ahead - 0.05, p.xy[:, 0]), at(ahead - 0.05, p.xy[:, 1])
        n = max(math.hypot(ax - bx, ay - by), 1e-6)
        tx, ty = (ax - bx) / n, (ay - by) / n
        off = (p.xy[k, 0] - x) * -ty + (p.xy[k, 1] - y) * tx
        fix = max(-1.0, min(1.0, 3.0 * off))

        want = self._heading(p, k, x, y, yaw)
        turn = math.remainder(want - yaw, math.tau)
        if self._before_trench(p, k) and abs(turn) > 0.2:
            v = min(v, 0.8)
        # Turning from standing takes the wheels' whole grip, so get moving first.
        rate = TURN_RATE * (1.0 if self._square(p, k, x, y) else max(0.2, min(1.0, speed)))
        omega = max(-rate, min(rate, 6.0 * turn))
        cx, cy = tx * v - ty * fix, ty * v + tx * fix
        # On a bump already, holding off from it would only keep us there.
        on_bump = _touches(self.field.bumps, OUTLINE, x, y, yaw)
        if on_bump:
            omega = 0.0
            v = LEAVE_BUMP / max(math.hypot(cx, cy), 1e-6)
            cx, cy = (cx * v, cy * v) if v > 1.0 else (cx, cy)
        walls = self.field.solid if on_bump else self.field.rects
        cx, cy = _hold_off(walls, OUTLINE, x, y, yaw, cx, cy, omega, robots)
        a = -omega * STEER_LAG
        cx, cy = cx * math.cos(a) - cy * math.sin(a), cx * math.sin(a) + cy * math.cos(a)
        top = self.config.robot_params.max_vel
        cx, cy = max(-top, min(top, cx)), max(-top, min(top, cy))
        return Drive(cx, cy, omega, True, self.goals.in_zone(x))

    def _before_trench(self, p: Path, k: int) -> bool:
        return any(self.field.trench_at(*q, 0.75) for q in p.xy[k : k + 5])

    def _square(self, p: Path, k: int, x, y) -> bool:
        ahead = p.xy[k : k + TRENCH_AHEAD]
        return bool(self.field.trench_at(x, y, 0.75)) or any(
            self.field.trench_at(*q, 0.3) for q in ahead
        )

    def _heading(self, p: Path, k: int, x, y, yaw) -> float:
        """Face along the path; square to a trench, which is too narrow to turn in, either way
        round: backing through beats stopping to turn."""
        if self._square(p, k, x, y):
            return 0.0 if math.cos(yaw) >= 0.0 else math.pi
        i, j = min(k + 2, len(p.xy) - 2), min(k + 6, len(p.xy) - 1)
        d = p.xy[j] - p.xy[i]
        if np.hypot(*d) <= 0.05:
            return yaw
        return math.atan2(d[1], d[0])
