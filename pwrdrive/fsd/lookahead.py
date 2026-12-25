"""The command for the next tick: many candidates are driven 0.44 s ahead in a model of the swerve
drive, and the one that follows the path best without touching anything wins."""

from __future__ import annotations

import math

import numpy as np

from .field_map import HALF, REACH, RES, njit

STEP_S = 0.02
STEPS = 22
ARM = 0.2921  # m, wheels fore and aft and to the side of the centre
MASS, MOI = 57.0, 6.4
STEER_K, STEER_MAX = 4.0, 6.11  # 1/s, rad/s: how fast a wheel turns to where it is told
STEER_GAIN = 1.0 - math.exp(-STEER_K * STEP_S)
DRIVE_K, SIDE_K = MASS / 4 / 0.078, 400.0  # N per m/s along and across a wheel
GRIP = 1.2 * MASS * 9.81 / 4  # N
MARGIN = 0.12  # m kept to structures where there is room
ROBOT_MARGIN = 0.25
INTAKE = 0.337
BESIDE = 0.03  # m kept to a standing robot when driving slowly to a point beside it
# m of clearance at the centre with which no point of the outline can be within MARGIN: the
# farthest one's distance, and what reading each of the two off the grid can be out by.
ROOMY = MARGIN + math.hypot(REACH, INTAKE) + 2.0 * math.sqrt(2.0) * RES


def _outline() -> np.ndarray:
    side = np.linspace(-HALF, HALF, 6)
    pts = [(HALF, s) for s in side] + [(-HALF, s) for s in side]
    pts += [(s, HALF) for s in side[1:-1]] + [(s, -HALF) for s in side[1:-1]]
    pts += [(REACH, s) for s in (-INTAKE, -INTAKE / 3, INTAKE / 3, INTAKE)]
    return np.array(pts)


OUTLINE = _outline()


@njit
def _clear(grid, x, y):
    u, v = x / RES, y / RES
    i = min(max(int(u), 0), grid.shape[0] - 2)
    j = min(max(int(v), 0), grid.shape[1] - 2)
    a, b = min(max(u - i, 0.0), 1.0), min(max(v - j, 0.0), 1.0)
    return (1 - a) * ((1 - b) * grid[i, j] + b * grid[i, j + 1]) + a * (
        (1 - b) * grid[i + 1, j] + b * grid[i + 1, j + 1]
    )


@njit
def _wrap(a):
    a += math.pi
    if not 0.0 <= a < 2.0 * math.pi:  # a remainder is slow, and most angles need none
        a %= 2.0 * math.pi
    return a - math.pi


@njit
def _outline_clear(grid, outline, x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    best = 1e9
    for k in range(outline.shape[0]):
        ox, oy = outline[k]
        best = min(best, _clear(grid, x + c * ox - s * oy, y + s * ox + c * oy))
    return best


@njit
def _robots_clear(robots, x, y, yaw, t):
    """Distance between our bumper square and theirs, taken as rounded boxes."""
    best = 1e9
    for r in range(robots.shape[0]):
        ryaw = robots[r, 2]
        dx, dy = robots[r, 0] + robots[r, 3] * t - x, robots[r, 1] + robots[r, 4] * t - y
        d = math.hypot(dx, dy)
        if d > 2.5:
            continue
        reach = 0.0
        for a, sign in ((yaw, 1.0), (ryaw, -1.0)):
            c, s = math.cos(a), math.sin(a)
            u = sign * (dx * c + dy * s) / max(d, 1e-6)
            w = abs(-dx * s + dy * c) / max(d, 1e-6)
            front = REACH if u > 0.0 else HALF
            reach += min(front / max(abs(u), 1e-6), HALF / max(w, 1e-6))
        best = min(best, d - reach)
    return best


@njit
def _box_gap(ax, ay, ayaw, ahx, ahy, bx, by, byaw, bhx, bhy):
    """At most the distance between two turned boxes, negative where they overlap."""
    dx, dy, best = bx - ax, by - ay, -1e9
    turn = byaw - ayaw
    c, s = abs(math.cos(turn)), abs(math.sin(turn))
    for yaw, hx, hy, ox, oy in ((ayaw, ahx, ahy, bhx, bhy), (byaw, bhx, bhy, ahx, ahy)):
        u, w = math.cos(yaw), math.sin(yaw)
        best = max(best, abs(dx * u + dy * w) - hx - ox * c - oy * s)
        best = max(best, abs(dy * u - dx * w) - hy - ox * s - oy * c)
    return best


@njit
def _apart(robots, x, y, yaw):
    """The least gap between our robot and any of `robots`, everybody's intake out."""
    mid, deep = 0.5 * (REACH + HALF), 0.5 * (REACH - HALF)
    best = 1e9
    for r in range(robots.shape[0]):
        rx, ry, ryaw = robots[r, 0], robots[r, 1], robots[r, 2]
        if math.hypot(rx - x, ry - y) > 2.5:
            continue
        for ours in (False, True):
            ax, ay, ahx, ahy = x, y, HALF, HALF
            if ours:
                ax, ay, ahx, ahy = x + mid * math.cos(yaw), y + mid * math.sin(yaw), deep, INTAKE
            for theirs in (False, True):
                bx, by, bhx, bhy = rx, ry, HALF, HALF
                if theirs:
                    bx, by = rx + mid * math.cos(ryaw), ry + mid * math.sin(ryaw)
                    bhx, bhy = deep, INTAKE
                best = min(best, _box_gap(ax, ay, yaw, ahx, ahy, bx, by, ryaw, bhx, bhy))
    return best


@njit
def _way_in(robots, x, y, yaw, to_x, to_y, heading):
    """Whether turning to `heading` on the spot and then going straight to a point keeps clear."""
    turn = _wrap(heading - yaw)
    for k in range(25):
        if _apart(robots, x, y, yaw + turn * k / 24) < BESIDE:
            return False
        f = k / 24
        if _apart(robots, x + f * (to_x - x), y + f * (to_y - y), heading) < BESIDE:
            return False
    return True


def _headings(robots, yaw, x, y, heading):
    """Those to try at a point, the nearest first: as it is, or square to a robot that is near or
    to the way to it."""
    if heading is not None:
        return (heading,)
    dx, dy = robots[:, 0] - x, robots[:, 1] - y
    near = np.hypot(dx, dy) < 2.0
    square = (*robots[near, 2], *np.arctan2(dy[near], dx[near]))
    turns = [math.remainder(s + k * math.pi / 2 - yaw, math.tau) for s in square for k in range(4)]
    return [yaw + turn for turn in (0.0, *sorted(turns, key=abs))]


def room_beside(robots, x, y, heading) -> bool:
    """Whether our robot can stand at a point among `robots`, turned to `heading`; None: somehow."""
    ways = _headings(robots, 0.0, x, y, heading)
    return any(_apart(robots, x, y, h) >= BESIDE for h in ways)


def way_in(robots, pose, to, heading) -> float | None:
    """The heading, the nearest or the one asked, in which our robot can go straight to a point
    past `robots` that stand by it; None if there is none."""
    for h in _headings(robots, pose[2], *to, heading):
        if _way_in(robots, *pose, *to, h):
            return float(h)
    return None


@njit
def _steer(az, cmd, c, s, out):
    bx, by, w = c * cmd[0] + s * cmd[1], -s * cmd[0] + c * cmd[1], cmd[2]
    for m in range(4):
        rx, ry = ARM * (1 if m < 2 else -1), ARM * (1 if m % 2 == 0 else -1)
        mx, my = bx - w * ry, by + w * rx
        speed, err = math.hypot(mx, my), _wrap(math.atan2(my, mx) - az[m])
        if abs(err) > 0.5 * math.pi:
            err, speed = _wrap(err + math.pi), -speed
        turn = err * STEER_GAIN
        if abs(err) >= 0.026:
            az[m] = _wrap(az[m] + min(max(turn, -STEER_MAX * STEP_S), STEER_MAX * STEP_S))
        out[m] = speed


@njit
def steer(az, cmd, yaw):
    """Turn the wheels one tick toward a field-relative command. Returns each wheel's speed."""
    out = np.empty(4)
    _steer(az, cmd, math.cos(yaw), math.sin(yaw), out)
    return out


@njit
def _drive(az, speeds, pose, vel, c, s):
    """Move the robot one tick by the forces of its wheels. `c` and `s` are of its heading."""
    bx, by, w = c * vel[0] + s * vel[1], -s * vel[0] + c * vel[1], vel[2]
    fx = fy = torque = 0.0
    for m in range(4):
        rx, ry = ARM * (1 if m < 2 else -1), ARM * (1 if m % 2 == 0 else -1)
        ca, sa = math.cos(az[m]), math.sin(az[m])
        gx, gy = bx - w * ry, by + w * rx
        roll, side = gx * ca + gy * sa, gy * ca - gx * sa
        push = DRIVE_K * (speeds[m] - roll)
        top = MASS / 4 * (max(5.7 - 1.36 * abs(roll), 1.0) if push * roll > 0.0 else 8.2)
        push = min(max(push, -top), top)
        hold = math.sqrt(max(GRIP * GRIP - push * push, 0.0))
        drag = min(max(-SIDE_K * side, -hold), hold)
        x, y = push * ca - drag * sa, push * sa + drag * ca
        fx, fy, torque = fx + x, fy + y, torque + rx * y - ry * x
    bx, by = fx / MASS * STEP_S, fy / MASS * STEP_S
    vel[0] += c * bx - s * by
    vel[1] += s * bx + c * by
    vel[2] += torque / MOI * STEP_S
    pose[0] += vel[0] * STEP_S
    pose[1] += vel[1] * STEP_S
    pose[2] += vel[2] * STEP_S


@njit
def roll(az, pose, vel, waiting, cmd, steps):
    """Where a command held for `steps` ticks takes the robot; `waiting` is the command sent last
    tick, which the drivetrain only acts on now."""
    az, pose, vel = az.copy(), pose.copy(), vel.copy()
    out, speeds = np.empty((steps, 6)), np.empty(4)
    for k in range(steps):
        c, s = math.cos(pose[2]), math.sin(pose[2])
        _steer(az, waiting if k == 0 else cmd, c, s, speeds)
        _drive(az, speeds, pose, vel, c, s)
        out[k, :3], out[k, 3:] = pose, vel
    return out


@njit
def _near_cost(low, near, clear0, robot0):
    cost = 40.0 * max(MARGIN - low, 0.0) ** 2 + 60.0 * max(min(0.05, clear0 - 0.005) - low, 0.0)
    cost += 4.0 * max(ROBOT_MARGIN - near, 0.0) ** 2
    return cost + 15.0 * max(min(0.05, robot0 - 0.01) - near, 0.0)


@njit
def _cost(az, pose, vel, waiting, want, last, cmd, grid, outline, robots, clear0, robot0, best, sp):
    """What a command costs, or infinity once it is sure to cost more than `best`. No term is
    negative, so what has been added up so far is a floor. Drives `az`, `pose` and `vel`."""
    ahead = 0.004 * ((cmd[0] - last[0]) ** 2 + (cmd[1] - last[1]) ** 2)
    ahead += 0.001 * (cmd[2] - last[2]) ** 2
    beaten = best * (1.0 + 1e-9)
    cost, low, near, end, n = 0.0, 1e9, 1e9, 1e9, 0
    if ahead > beaten:
        return np.inf
    for k in range(STEPS):
        c, s = math.cos(pose[2]), math.sin(pose[2])
        _steer(az, waiting if k == 0 else cmd, c, s, sp)
        _drive(az, sp, pose, vel, c, s)
        x, y, yaw = pose[0], pose[1], pose[2]
        seen = False
        while n < want.shape[0] and int(want[n, 4]) == k:
            dx, dy = x - want[n, 0], y - want[n, 1]
            along = dx * math.cos(want[n, 3]) + dy * math.sin(want[n, 3])
            across = dy * math.cos(want[n, 3]) - dx * math.sin(want[n, 3])
            turn = _wrap(yaw - want[n, 2])
            cost += 4.0 * along * along + 12.0 * across * across + want[n, 5] * turn * turn
            n += 1
            seen = True
        if seen and cost + ahead > beaten:
            return np.inf
        if k % 3 == 1 or k == STEPS - 1:
            clear = 1e9
            if _clear(grid, x, y) < ROOMY:
                clear = _outline_clear(grid, outline, x, y, yaw)
            if k == STEPS - 1:
                end = clear
        if k % 3 == 1:
            low = min(low, clear)
            near = min(near, _robots_clear(robots, x, y, yaw, (k + 1) * STEP_S))
            if (low < MARGIN or near < ROBOT_MARGIN) and (
                cost + ahead + _near_cost(low, near, clear0, robot0) > beaten
            ):
                return np.inf
    # Already too close: only getting closer still is held against a candidate.
    cost += 40.0 * max(MARGIN - low, 0.0) ** 2 + 4.0 * max(MARGIN - end, 0.0)
    cost += 60.0 * max(min(0.05, clear0 - 0.005) - low, 0.0)
    cost += 4.0 * max(ROBOT_MARGIN - near, 0.0) ** 2
    cost += 15.0 * max(min(0.05, robot0 - 0.01) - near, 0.0)
    cost += 0.004 * ((cmd[0] - last[0]) ** 2 + (cmd[1] - last[1]) ** 2)
    return cost + 0.001 * (cmd[2] - last[2]) ** 2


@njit
def choose(cands, want, az, pose, vel, last, grid, outline, robots):
    """The candidate that costs least. The rows of `want` are in order of their model step."""
    clear0 = _outline_clear(grid, outline, pose[0], pose[1], pose[2])
    robot0 = _robots_clear(robots, pose[0], pose[1], pose[2], 0.0)
    best, which = 1e18, 0
    az1, pose1, vel1, speeds = np.empty(4), np.empty(3), np.empty(3), np.empty(4)
    for n in range(cands.shape[0]):
        az1[:], pose1[:], vel1[:] = az, pose, vel
        cost = _cost(az1, pose1, vel1, last, want, last, cands[n], grid, outline, robots,
                     clear0, robot0, best, speeds)  # fmt: skip
        if cost < best:
            best, which = cost, n
    return which


def room_for(grid, x: float, y: float, yaw: float) -> float:
    """Clearance of the robot's outline, intake out."""
    return float(_outline_clear(grid, OUTLINE, x, y, yaw))


def way_out(grid, robots, pose) -> np.ndarray | None:
    """The direction in which the robot, turned as it is, gets the most room; None in the open."""
    robots = robots * (1.0, 1.0, 1.0, 0.0, 0.0)
    room = lambda x, y: min(_outline_clear(grid, OUTLINE, x, y, pose[2]),  # noqa: E731
                            _robots_clear(robots, x, y, pose[2], 0.0))  # fmt: skip
    if room(pose[0], pose[1]) > MARGIN:
        return None
    ways = np.linspace(0.0, math.tau, 24, endpoint=False)
    ways = np.column_stack((np.cos(ways), np.sin(ways)))
    return ways[np.argmax([sum(min(room(*(pose[:2] + d * w)), 0.3) for d in (0.1, 0.25, 0.4))
                           for w in ways])]  # fmt: skip


_WAYS = np.radians((0.0, 12.0, -12.0, 30.0, -30.0, 60.0, -60.0, 100.0, -100.0, 180.0))
_ROUND = np.linspace(0.0, math.tau, 8, endpoint=False)


def candidates(base: np.ndarray, last: np.ndarray, top: float) -> np.ndarray:
    """Commands around the one the path asks for, and a coarse ring for getting out of trouble."""
    vx, vy, w = base
    spins = np.array((w, 0.4 * w, 0.0, w + 1.5, w - 1.5))
    c, s = np.cos(_WAYS), np.sin(_WAYS)
    way = np.column_stack((vx * c - vy * s, vx * s + vy * c))
    near = (np.array((1.0, 1.25, 0.65, 0.3))[:, None, None] * way).reshape(-1, 2)
    ring = np.column_stack((np.cos(_ROUND), np.sin(_ROUND)))
    ring = np.concatenate((0.5 * ring, 1.5 * ring))
    a = np.column_stack((np.repeat(near, len(spins), 0), np.tile(spins, len(near))))
    turn = np.array((w, 3.0, -3.0))
    b = np.column_stack((np.repeat(ring, 3, 0), np.tile(turn, len(ring))))
    still = np.column_stack((np.zeros((5, 2)), (w, 3.0, -3.0, 1.0, -1.0)))
    out = np.concatenate((base[None], last[None], np.zeros((1, 3)), still, a, b))
    out[:, :2] = np.clip(out[:, :2], -top, top)
    return out
