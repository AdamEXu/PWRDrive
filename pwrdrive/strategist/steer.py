"""Ordinary steering under the interface: the last two metres to a goal and to places at a wall,
where the learned driver loses balls, and the way over a bump when both trenches are taken.

Its command takes the place of the network's before the safety filter, so the speed cap, the room
left to other robots and the filter are the same for both. Between the two it goes over in `BLEND`
steps, and neither may change the command faster than `SLEW` while ordinary steering has any share
in it."""

from __future__ import annotations

import math

from pwrdrive.learned_driving.baseline import (
    _follow,
    _near_lane,
    _off_square,
    _on_lane,
    _square_err,
)
from pwrdrive.learned_driving.field import OUR_HALF
from pwrdrive.learned_driving.geometry import in_gap, keepout_gap, njit, route_table, wrap
from pwrdrive.learned_driving.sweeps import NEW_TRIP
from pwrdrive.sim2d.robots import load_robots

NEAR, LEAVE = 2.0, 2.3  # m to the goal at which ordinary steering takes over and gives back
IN_THE_WAY = 1.05  # m from the way to the goal: another robot there is left to the learned driver
BLEND = 0.25  # a decision
SLEW, SPIN_SLEW = 8.0, 40.0  # m/s^2, rad/s^2
PICKUP_SPEED, PICKUP_WITHIN = 1.8, 0.9
WALL_SPEED, WALL_WITHIN = 0.8, 0.45
TURN, TURN_LEAD_S, TURN_RATE = 6.0, 0.08, 5.0
NOSE_NEAR = 0.45  # m from a goal within which the heading is kept
THROUGH = 2.0  # m a goal to drive through is taken to go on

KEEP, PASSING = 0.0, 0.07  # m left to a structure at a goal beside it, and on the way
# s, for the lag of the command and of the pose. Less toward a wall with fuel at it: a ball that
# rests there is taken only from within 0.05 m of the wall.
LEAD_S, BALL_LEAD_S = 0.2, 0.15
CLOSE_GAIN, CLOSE_BRAKE = 6.0, 3.0  # 1/s, m/s^2: how fast it may close on a structure
# m from a wall within which the lowered intake closes on it at no more than `WALL_SPEED`, wherever
# the goal is: its own pose can be that far off.
SLOW_WITHIN = 0.3
AT_WALL = 0.8  # m from a wall within which the middle of a robot that goes for a ball there is
# Wheels that start to turn push along the way they still point: away from the wall only if the
# command leans that way.
LEAN, LEAN_WITHIN = 0.2, 0.15  # of the speed along a wall, and m from `PASSING` where it fades out
BACK_OFF = 0.4  # m/s at most, away from one that is nearer than `KEEP`

OTHER, ROOM = 0.5, 0.15  # m from another robot's centre to its bumper, and left before it
OUR_LEAD_S, ITS_LEAD_S = 0.25, 0.3  # for the lag of the command, and to be out of its way in time
ROOM_GAIN, ROOM_BRAKE = 3.0, 3.0  # 1/s, m/s^2
YIELD = 0.6  # m/s at most, away from one that is nearer
COMES, STEP_ASIDE, ASIDE_WITHIN = 0.5, 1.0, 0.6  # m/s, m/s, m: out of the path of one that comes
OWN_WAY = 0.3  # s, how much its own command counts in which side it leaves that path to
FOLLOW = 0.5  # share of the speed at which one goes away that it may add
FRESH_S, ROOM_FAR = 0.8, 4.0  # tracks older or further than this are left out
LEAVE_AHEAD, LEAVE_ROOM, LEAVE_WAYS = 0.8, 1.1, 24  # m on its way, m from others' centres, headings
HELD_S, HELD_SPEED, PUSH_S = 1.0, 0.3, 1.5  # stopped by that for so long, it pushes on for so long

GATE_NEAR = 0.15  # m before a trench or bump in which a robot already closes it to the referee
OWN_ERROR, PARTNER_ERROR = 0.05, 0.6  # m, of its own pose and of a track across the field
OWN_SLOW, PARTNER_SLOW = 0.6, 1.2  # m/s, faster ones go through
PARTNER_S, CLEARS = 2.0, 4.0  # s a partner is thought to stay unseen, so many times less if seen
BOTH_S, OUT_MOST_S = 0.2, 2.0  # s both are closed before it leaves, and that it stays out at most
OUT_SPEED, OUT_ASIDE = 1.5, 0.4  # m/s
OUT_AHEAD = 0.5  # m further it goes to leave on the side of its goal
OUT_EVERY = 5.0  # s, one leave in so many, and one more at once, so that it gets through

STANDS, GOES, SENT = 0.15, 0.3, 0.5  # m/s: slower stands, faster is free, sent less is not held up
HALF_OTHER = 0.5  # m from another robot's centre to its bumper
BESIDE = 0.15  # m between bumpers, within which another robot may be what holds it
NO_SPIN_S, BACK_S = 0.6, 1.0  # s it has stood when it stops turning, and when it backs out
BACK_FOR_S, BACK_SPEED, BACK_SPIN = 0.5, 0.8, 2.0  # s, m/s, rad/s
CALM_S = 0.8  # without turning once it is free
SQUARE = 0.3  # rad from square to a trench within which one that was caught drives on into it
WAITS = 1.0  # m between bumpers, within which one that the safety filter holds waits for a robot
FAR = 0.4  # m from its goal, beyond which what a robot asks for counts though it is held back
CREEPS, ENTERS, MOUTH_S = 0.35, 0.6, 0.4  # m/s, m/s, s: in this slow, sent in this fast, so long
SLIDES = 0.45  # m/s, faster along the mouth it is not stuck in it either
OUTSIDE, INSIDE, ASIDE = 0.7, 0.25, 0.55  # m from a trench's mouth, and from the middle of its lane
TO_WALL = 0.6  # m/s along the mouth while backing out of it and going in again
PAST_S, SHIFT_S = 1.2, 0.6  # s it does not come off the wall going in, and drives toward it
POCKET_S, POCKET_END = 2.5, 0.5  # s at most to leave it, m past its end


def _nose() -> tuple[float, float, float]:
    """(ahead, half width, radius) of the lowered intake, a bar with round ends across the front."""
    robots = load_robots()
    k, shapes = robots.names.index("4765 intake down"), robots.shapes
    bar = shapes.verts[k, 1, : shapes.count[k, 1]]
    return float(bar[:, 0].max()), float(abs(bar[:, 1]).max()), float(shapes.radius[k, 1])


NOSE_AHEAD, NOSE_SIDE, NOSE_R = _nose()

LEAVES_POCKET = -1.0  # `Brain.jam`
FREE, GOING, CROSSING = 0, 1, 2  # `Brain.over`
TAKEN_SPEED, TAKEN_ROOM = 0.6, 0.75  # m/s, m: a robot this slow this near a lane shuts it
SHUT, SHUT_MOST = 75, 100  # ticks both trenches are shut before a bump is taken, and counted
CROSS_SPEED = 2.0  # m/s, enough not to hang on the crest
BUMP_SIDE = 0.55  # m from a bump's end to the middle of a robot on it
BUMP_ROOM = 0.25  # m from the bumper to the bump before driving on
CLEAR_AHEAD = 1.1  # m, other robots from the line across
GIVE_UP = 300  # ticks


@njit
def set_goal(v, F, A, w, i, x, y, stop, face):
    """`sweeps._aim` for robot `i`: what a new goal does to the driver's task."""
    first = A.first[w, i]
    moved = A.moved[w, i]
    moved[0], moved[1] = (0.0, 0.0) if first else (x - v.tx[i], y - v.ty[i])
    if first or x != v.tx[i] or y != v.ty[i]:
        v.tx[i], v.ty[i] = x, y
        route_table(F, x, y, v.table[i])
    dx, dy = x - v.x[i], y - v.y[i]
    if first or math.hypot(dx, dy) > 0.2:
        v.tyaw[i] = math.atan2(dy, dx)
    if not math.isnan(face):
        v.tyaw[i] = face
    A.face[w, i] = face
    at = A.anchor[w, i]
    if first or math.hypot(x - at[0], y - at[1]) > NEW_TRIP:
        at[0], at[1] = x, y
        v.t0[i] = v.tick if first else v.tick - 1
    A.goal[w, i, 0], A.goal[w, i, 1], A.stop[w, i], A.first[w, i] = x, y, stop, False


@njit
def _to_segment(px, py, x0, y0, x1, y1):
    dx, dy = x1 - x0, y1 - y0
    t = min(max(((px - x0) * dx + (py - y0) * dy) / max(dx * dx + dy * dy, 1e-9), 0.0), 1.0)
    return math.hypot(x0 + t * dx - px, y0 + t * dy - py)


# --- the last metres ----------------------------------------------------------------------


@njit
def takes_over(v, A, w, i):
    """Whether ordinary steering has the robot: a ball or a place to stop is near or at a wall, and
    nobody is in the way. A goal to drive through stays with the learned driver, which shadows a
    robot more closely."""
    x, y, (gx, gy) = v.x[i], v.y[i], A.goal[w, i]
    d = math.hypot(gx - x, gy - y)
    if not A.stop[w, i] and A.ball[w, i] < 0:
        return False
    if math.isnan(A.face[w, i]) and d > (LEAVE if A.mix[w, i] > 0.0 else NEAR):
        return False
    if d > NEAR:
        gx, gy = v.wx[i], v.wy[i]
        leg = math.hypot(gx - x, gy - y)
        gx, gy = x + (gx - x) * min(NEAR / max(leg, 1e-6), 1.0), y + (gy - y) * min(
            NEAR / max(leg, 1e-6), 1.0)  # fmt: skip
    for j in range(v.n):
        if j == i:
            continue
        ox, oy = v.track[i, j, 0], v.track[i, j, 1]
        if (ox - x) * (gx - x) + (oy - y) * (gy - y) <= 0.0:
            continue
        if _to_segment(ox, oy, x, y, gx, gy) < IN_THE_WAY:
            return False
    return True


@njit
def near_command(v, F, N, A, w, i, bx, by):
    """(vx, vy, omega) toward the goal in the alliance's own frame, nose first over the ball at
    (bx, by) if it goes for one."""
    x, y, yaw, vx, vy = v.x[i], v.y[i], v.yaw[i], v.vx[i], v.vy[i]
    gx, gy = A.goal[w, i]
    wx, wy, face, cap = v.wx[i], v.wy[i], A.face[w, i], v.max_speed[i]
    d = math.hypot(gx - x, gy - y)
    wall = not math.isnan(face)
    near = math.hypot(bx - x, by - y)
    if A.ball[w, i] >= 0 and near < PICKUP_WITHIN:
        cap = min(cap, PICKUP_SPEED)
    if wall and d < WALL_WITHIN:
        cap = min(cap, WALL_SPEED)
    tail = max(v.path[i] - math.hypot(wx - x, wy - y), 0.0) + (0.0 if A.stop[w, i] else THROUGH)
    ux, uy = _follow(F, N, x, y, vx, vy, wx, wy, tail, cap)
    turn = 0.0
    if _near_lane(F, x, y, vx, vy, wx, wy):
        turn = _square_err(F, yaw, v.tyaw[i], gx, gy)
    elif wall and d < 1.2:
        turn = wrap(face - yaw)
    elif A.ball[w, i] >= 0 and near > NOSE_NEAR and not wall:
        turn = wrap(math.atan2(by - y, bx - x) - yaw)
        if near < 1.3:
            slow = min(max(math.cos(turn), 0.3), 1.0)
            ux, uy = ux * slow, uy * slow
    elif math.hypot(wx - x, wy - y) > NOSE_NEAR:
        turn = wrap(math.atan2(wy - y, wx - x) - yaw)
    spin = TURN * (turn - TURN_LEAD_S * v.w[i])
    return ux, uy, min(max(spin, -TURN_RATE), TURN_RATE)


@njit
def _reach(nx, ny, yaw, down):
    """How far the robot reaches from its centre toward (nx, ny)."""
    ahead = nx * math.cos(yaw) + ny * math.sin(yaw)
    side = abs(ny * math.cos(yaw) - nx * math.sin(yaw))
    body = OUR_HALF * (abs(ahead) + side)
    return max(body, NOSE_AHEAD * ahead + NOSE_SIDE * side + NOSE_R) if down else body


@njit
def _intake_leads(nx, ny, yaw, down):
    return down and _reach(nx, ny, yaw, True) > _reach(nx, ny, yaw, False)


@njit
def _slow_enough(left):
    """m/s toward a wall `left` m from the lowered intake."""
    return math.sqrt(WALL_SPEED**2 + 2.0 * CLOSE_BRAKE * max(left - SLOW_WITHIN, 0.0))


@njit
def _held_off(v, i, nx, ny, room, keep, lean, lead, down, slow, ux, uy, spin):
    """(ux, uy) with no more speed toward a face than its distance allows, and the share of the
    turn there is room for. (nx, ny) points to the face, `room` is from the robot's centre. `slow`:
    the lowered intake comes no faster than `WALL_SPEED` over the last `SLOW_WITHIN`."""
    closing = v.vx[i] * nx + v.vy[i] * ny
    now = _reach(nx, ny, v.yaw[i], down)
    then = _reach(nx, ny, v.yaw[i] + lead * 0.5 * (v.w[i] + spin), down)
    left = room - max(now, then) - max(closing, 0.0) * lead - keep
    if left > 0.0:
        most = min(CLOSE_GAIN * left, math.sqrt(2.0 * CLOSE_BRAKE * left))
    else:
        most = max(CLOSE_GAIN * left, -BACK_OFF)
    if slow and _intake_leads(nx, ny, v.yaw[i], down):
        most = min(most, _slow_enough(left))
    if left < LEAN_WITHIN:
        share = max(left / LEAN_WITHIN, 0.0)
        most = share * most + (1.0 - share) * min(most, -lean * abs(uy * nx - ux * ny))
    over = ux * nx + uy * ny - most
    if over > 0.0:
        ux, uy = ux - over * nx, uy - over * ny
    grows = then - now
    share = min(max((room - now) / grows, 0.0), 1.0) if grows > 0.01 else 1.0
    return ux, uy, share


@njit
def _widest(F, o, x, y, yaw, down):
    """The face of structure `o` with the most room to the robot, and that room."""
    far, at = -1e9, 0
    for k in range(F.poly_n[o]):
        nx, ny = F.poly_h[o, k, 0], F.poly_h[o, k, 1]
        room = nx * x + ny * y - F.poly_h[o, k, 2] - _reach(-nx, -ny, yaw, down)
        if room > far:
            far, at = room, k
    return far, at


@njit
def keep_off(v, F, i, there, fuel, down, slow, ux, uy, spin):
    """(ux, uy, spin) held off the walls and other structures of the map, by the reach of the
    lowered intake, which neither the route nor the safety filter knows of. `there`: its goal is
    beside it, else it goes past. `fuel`: it goes for some. Of a structure that is clear of the
    robot on two sides the one counts that is less in the way: a trench is entered past the corner
    of its post. `slow`: as in `_held_off`, for the walls."""
    x, y, turn = v.x[i], v.y[i], 1.0
    past = not there and not _on_lane(F, x, y)
    keep, lean = (PASSING, LEAN) if past else (KEEP, 0.0)
    for o in range(F.poly_n.shape[0]):
        _, at = _widest(F, o, x, y, v.yaw[i], down)
        least, best = 1e9, (ux, uy, 1.0)
        for k in range(F.poly_n[o]):
            nx, ny = -F.poly_h[o, k, 0], -F.poly_h[o, k, 1]
            room = -nx * x - ny * y - F.poly_h[o, k, 2]
            if k != at and room - _reach(nx, ny, v.yaw[i], down) <= 0.0:
                continue
            held = _held_off(v, i, nx, ny, room, keep, 0.0, LEAD_S, down, False, ux, uy, spin)
            change = math.hypot(held[0] - ux, held[1] - uy) + (1.0 - held[2]) * OUR_HALF * abs(spin)
            if change < least:
                least, best = change, held
        ux, uy, share = best
        turn = min(turn, share)
    for k in range(F.bound.shape[0]):
        nx, ny = F.bound[k, 0], F.bound[k, 1]
        room = F.bound[k, 2] - nx * x - ny * y
        faced = nx * math.cos(v.yaw[i]) + ny * math.sin(v.yaw[i]) > 0.9
        takes = fuel and faced and F.bound[k, 2] - nx * v.tx[i] - ny * v.ty[i] < AT_WALL
        lead = BALL_LEAD_S if takes else LEAD_S
        ux, uy, share = _held_off(v, i, nx, ny, room, keep, lean, lead, down, slow, ux, uy, spin)
        turn = min(turn, share)
    return ux, uy, turn * spin


@njit
def _wall_speed(v, F, i, k, down):
    """m/s that the robot may go toward wall `k`, no limit unless its lowered intake leads."""
    nx, ny = F.bound[k, 0], F.bound[k, 1]
    if not _intake_leads(nx, ny, v.yaw[i], down):
        return math.inf
    left = F.bound[k, 2] - nx * v.x[i] - ny * v.y[i] - _reach(nx, ny, v.yaw[i], down)
    left -= BALL_LEAD_S * max(v.vx[i] * nx + v.vy[i] * ny, 0.0)
    return _slow_enough(left)


@njit
def wall_share(v, F, i, down, ux, uy):
    """How much of a command keeps the lowered intake as slow toward the walls as `keep_off` does.
    For what comes after that: leaving room to robots and the safety filter, which does not know of
    the intake, may turn a command along a wall into one at it. The way it goes stays as it is."""
    share = 1.0
    for k in range(F.bound.shape[0]):
        toward = ux * F.bound[k, 0] + uy * F.bound[k, 1]
        if toward > WALL_SPEED:
            share = min(share, _wall_speed(v, F, i, k, down) / toward)
    return share


@njit
def past_walls(v, F, i, down, ux, uy):
    """(ux, uy) as slow toward the walls as `wall_share` wants it, at its full speed along them."""
    for k in range(F.bound.shape[0]):
        nx, ny = F.bound[k, 0], F.bound[k, 1]
        toward = ux * nx + uy * ny
        if toward > WALL_SPEED:
            over = max(toward - _wall_speed(v, F, i, k, down), 0.0)
            ux, uy = ux - over * nx, uy - over * ny
    return ux, uy


@njit
def give_room(v, i, down, ux, uy):
    """(ux, uy) that closes on no tracked robot faster than what is left of the way to it allows,
    and leaves the path of one that comes."""
    for _ in range(2):
        for j in range(v.n):
            t = v.track[i, j]
            if j == i or v.sage[i, j] > FRESH_S:
                continue
            dx, dy = t[0] - v.x[i], t[1] - v.y[i]
            d = math.hypot(dx, dy)
            if d > ROOM_FAR or d < 1e-6:
                continue
            nx, ny = dx / d, dy / d
            ours, comes = v.vx[i] * nx + v.vy[i] * ny, -(t[2] * nx + t[3] * ny)
            left = d - _reach(nx, ny, v.yaw[i], down) - OTHER - ROOM
            left -= OUR_LEAD_S * max(ours, 0.0) + ITS_LEAD_S * max(comes, 0.0)
            if left > 0.0:
                most = min(ROOM_GAIN * left, math.sqrt(2.0 * ROOM_BRAKE * left))
            else:
                most = max(ROOM_GAIN * left, -YIELD)
            over = ux * nx + uy * ny - most - FOLLOW * max(-comes, 0.0)
            if over > 0.0:
                ux, uy = ux - over * nx, uy - over * ny
            if comes > COMES and left < ASIDE_WITHIN:
                fast = math.hypot(t[2], t[3])
                px, py = -t[3] / fast, t[2] / fast
                if OWN_WAY * (ux * px + uy * py) < dx * px + dy * py:
                    px, py = -px, -py
                lack = STEP_ASIDE - (ux * px + uy * py)
                if lack > 0.0:
                    ux, uy = ux + lack * px, uy + lack * py
    return ux, uy


@njit
def pushes(v, wait, i, cut, dt):
    """Whether it goes on regardless of who is in the way. `cut`: m/s that `give_room` took off."""
    if wait[0] < 0.0:
        wait[0] = min(wait[0] + dt, 0.0)
    elif cut > HELD_SPEED and math.hypot(v.vx[i], v.vy[i]) < HELD_SPEED:
        wait[0] += dt
        if wait[0] >= HELD_S:
            wait[0] = -PUSH_S
    else:
        wait[0] = max(wait[0] - dt, 0.0)
    return wait[0] < 0.0


@njit
def way_out(v, F, i, j, last, most_x, clears, ux, uy):
    """(ux, uy) at the speed cap away from robot `j`: of all headings the one that gains most on it
    with room to other robots and structures, and rather where the robot goes or wants to go.
    `most_x`: how far from its own wall it may be. `clears`: -1.0 or 1.0, the way along x that opens
    a passage (`open_gate`), or 0.0."""
    x, y, half = v.x[i], v.y[i], v.half[i]
    jx, jy = v.track[i, j, 0], v.track[i, j, 1]
    d, want, gone = math.hypot(jx - x, jy - y), math.hypot(ux, uy), math.hypot(last[0], last[1])
    room0, best, bx, by = keepout_gap(F, x, y, v.yaw[i], half), -1e9, 0.0, 0.0
    inside = in_gap(F, x, y)
    for k in range(LEAVE_WAYS):
        way = 2.0 * math.pi * k / LEAVE_WAYS
        cx, cy = math.cos(way), math.sin(way)
        px, py = x + LEAVE_AHEAD * cx, y + LEAVE_AHEAD * cy
        gain = (math.hypot(jx - px, jy - py) - d) / LEAVE_AHEAD + clears * cx
        if want > 0.1:
            gain += 0.2 * (cx * ux + cy * uy) / want
        if gone > 0.1:
            gain += 0.4 * (cx * last[0] + cy * last[1]) / gone
        if cx * (jx - x) + cy * (jy - y) > 0.1 * d:
            gain -= 2.0
        for part in (0.5, 1.0, 2.0):
            room = keepout_gap(F, x + part * (px - x), y + part * (py - y), v.yaw[i], half)
            if room < min(0.05, room0):
                gain -= 1.0
        if not inside and in_gap(F, px, py):
            gain -= 2.0
        for q in range(v.n):
            tx, ty = v.track[i, q, 0], v.track[i, q, 1]
            if q in (i, j) or v.sage[i, q] > FRESH_S or cx * (tx - x) + cy * (ty - y) <= 0.0:
                continue
            short = LEAVE_ROOM - _to_segment(tx, ty, x, y, px, py)
            if short > 0.0:
                gain -= 0.5 + short
        if px > most_x and cx > 0.0:
            gain -= 4.0
        if gain > best:
            best, bx, by = gain, cx, cy
    return bx * v.max_speed[i], by * v.max_speed[i]


@njit
def stay_out(v, i, j, apart, ux, uy):
    """(ux, uy) that comes no nearer to robot `j` than `apart` between centres."""
    dx, dy = v.track[i, j, 0] - v.x[i], v.track[i, j, 1] - v.y[i]
    d = max(math.hypot(dx, dy), 1e-6)
    over = (ux * dx + uy * dy) / d - ROOM_GAIN * max(d - apart, 0.0)
    if over > 0.0:
        ux, uy = ux - over * dx / d, uy - over * dy / d
    return ux, uy


@njit
def blended(A, w, i, net, near, dt, out):
    """The network's command and ordinary steering's (m/s, rad/s), mixed by how far the one has
    taken over from the other, and held to `SLEW` from the last one sent. Whether that held it."""
    k = A.mix[w, i]
    for q in range(3):
        out[q] = (1.0 - k) * net[q] + k * near[q]
    last = A.sent[w, i, 0]
    dx, dy = out[0] - last[0], out[1] - last[1]
    cut = min(SLEW * dt / max(math.hypot(dx, dy), 1e-9), 1.0)
    out[0], out[1] = last[0] + cut * dx, last[1] + cut * dy
    most = SPIN_SLEW * dt
    turn = min(max(out[2] - last[2], -most), most)
    held = cut < 1.0 or turn != out[2] - last[2]
    out[2] = last[2] + turn
    return held


@njit
def _mouth(F, x, y, ux, uy):
    """(into, wall) of the trench along x whose mouth the robot is at and is sent into, each a
    sign along its axis, or zeros. A trench lies between a wall and one post, so the post is what
    stops a robot there, wherever it takes itself to be: `wall` is the way off it."""
    for k in range(F.lane.shape[0]):
        x0, y0, x1, y1, reach = F.lane[k, 4:9]
        off = max(x0 + reach - x, x - x1 + reach)
        if not -INSIDE < off < OUTSIDE or abs(y - 0.5 * (y0 + y1)) > ASIDE:
            continue
        into = 1.0 if x < 0.5 * (x0 + x1) else -1.0
        if into * ux >= max(ENTERS, abs(uy)):
            return into, 1.0 if y0 + y1 > F.width else -1.0
    return 0.0, 0.0


@njit
def _pocket(F, x, y):
    """(middle, low, high) of the gap behind the tower's uprights if the robot is in it: room
    enough for it between them and the wall only when square. Else NaN."""
    low, high, middle = 1e9, -1e9, math.nan
    left = x < 0.5 * F.length
    for o in range(F.poly_n.shape[0]):
        n = F.poly_n[o]
        near, far = F.poly_v[o, :n, 0].min(), F.poly_v[o, :n, 0].max()
        gap = near if left else F.length - far
        if 2.0 * OUR_HALF < gap < 2.0 * math.sqrt(2.0) * OUR_HALF:
            middle = 0.5 * near if left else 0.5 * (far + F.length)
            low = min(low, F.poly_v[o, :n, 1].min())
            high = max(high, F.poly_v[o, :n, 1].max())
    inside = low - POCKET_END < y < high + POCKET_END and abs(x - middle) < OUR_HALF
    return (middle, low, high) if inside else (math.nan, 0.0, 0.0)


@njit
def _squares(F, v, i):
    turn = _square_err(F, v.yaw[i], v.tyaw[i], v.tx[i], v.ty[i])
    return turn, min(max(TURN * (turn - TURN_LEAD_S * v.w[i]), -TURN_RATE), TURN_RATE)


@njit
def _backs_out(v, F, jam, i, dt):
    """The next command of a robot that backs out."""
    x, y = v.x[i], v.y[i]
    jam[1] -= dt
    size = max(math.hypot(jam[3], jam[4]), 1e-9)
    ux, uy = -BACK_SPEED * jam[3] / size, -BACK_SPEED * jam[4] / size
    spin = -min(max(jam[5] / max(jam[0], 1e-9), -BACK_SPIN), BACK_SPIN)
    calm = CALM_S
    if jam[6] == LEAVES_POCKET:
        middle, low, high = _pocket(F, x, y)
        if math.isnan(middle):
            jam[1] = 0.0
        else:
            turn = -_off_square(v.yaw[i])
            spin = min(max(TURN * (turn - TURN_LEAD_S * v.w[i]), -BACK_SPIN), BACK_SPIN)
            ux = min(max(TURN * (middle - x), -BACK_OFF), BACK_OFF)
            uy = BACK_SPEED if 2.0 * y >= low + high else -BACK_SPEED
    elif jam[7] != 0.0:
        _, spin = _squares(F, v, i)
        calm = PAST_S
    if jam[1] <= 0.0:
        wall = jam[7]
        jam[:] = 0.0
        jam[0], jam[2], jam[7] = -dt, calm, wall
    return ux, uy, spin


@njit
def unjam(v, F, jam, sent, asked, on, i, down, dt, ux, uy, spin):
    """(ux, uy, spin) of a robot that stands although it would go somewhere, a wheel caught on a
    low bar or its corners between two walls: first without the turn, which sets its wheels against
    each other, then back the way it came with the last turn undone, or square out of the gap
    behind the tower. Beside another robot, which may be what holds it, it stops turning later and
    does not back out. One that hardly gets on in a trench's mouth has the post before it: unless a
    robot touches it, it backs out at once and goes in again along the wall. Free at a trench, it
    turns square before it goes on: its diagonal is wider than the trench.
    `jam`: s it has stood, less a decision after backing out, s left of that, s left without
    turning, what was sent while it stood, added up, s in a mouth or `LEAVES_POCKET`, and the way
    to the wall of the trench it enters again. `sent`: the last command, `asked`: what was wanted
    before anything held it back, `on`: whether the wheels were given it. Returned last: whether it
    backs out."""
    speed, x, y = math.hypot(v.vx[i], v.vy[i]), v.x[i], v.y[i]
    room = 1e9
    for j in range(v.n):
        if j == i:
            continue
        t = v.track[i, j]
        dx, dy = t[0] - x, t[1] - y
        d = max(math.hypot(dx, dy), 1e-6)
        room = min(room, d - _reach(dx / d, dy / d, v.yaw[i], down) - HALF_OTHER)
    beside = room < BESIDE
    if not on:
        jam[:] = 0.0
        return ux, uy, spin, False
    if jam[1] > 0.0 and room < (0.0 if jam[7] != 0.0 else BESIDE):
        jam[1] = jam[6] = jam[7] = 0.0
    if jam[1] > 0.0:
        ux, uy, spin = _backs_out(v, F, jam, i, dt)
        return ux, uy, spin, True
    goes, asks = math.hypot(sent[0], sent[1]), math.hypot(asked[0], asked[1])
    pocket = speed < CREEPS and not math.isnan(_pocket(F, x, y)[0])
    if (speed > GOES and not pocket) or max(goes, asks) < SENT:
        jam[0] = jam[3] = jam[4] = jam[5] = 0.0
    elif goes < SENT and room < WAITS:
        pass
    elif speed < STANDS or pocket:
        jam[0] += dt
        for q in range(3 if jam[0] > 0.5 * dt else 0):
            jam[3 + q] += dt * (sent[q] if goes >= SENT or q == 2 else asked[q])
    elif jam[0] > 0.0:
        left = max(jam[0] - 2.0 * dt, 0.0)
        jam[3:6] *= left / jam[0]
        jam[0] = left
    into, wall = _mouth(F, x, y, sent[0], sent[1])
    shifts = jam[7] != 0.0 and jam[2] > PAST_S - SHIFT_S
    moves = into * v.vx[i] > CREEPS or speed > SLIDES
    if shifts or into == 0.0:
        jam[6] = 0.0
    elif moves:
        jam[6] = max(jam[6] - 2.0 * dt, 0.0)
    elif room >= 0.0:
        jam[6] += dt
    if jam[6] >= MOUTH_S - 1e-6:
        jam[1], jam[3], jam[4], jam[5] = BACK_FOR_S, into * BACK_SPEED, -wall * TO_WALL, 0.0
        jam[6], jam[7] = 0.0, wall
        ux, uy, spin = _backs_out(v, F, jam, i, dt)
        return ux, uy, spin, True
    if jam[0] >= BACK_S and not beside:
        jam[1], jam[6] = (POCKET_S, LEAVES_POCKET) if pocket else (BACK_FOR_S, 0.0)
        jam[7] = 0.0
    if jam[0] >= (BACK_S if beside else NO_SPIN_S):
        jam[2] = max(jam[2], CALM_S)
    if jam[2] > 0.0:
        jam[2] -= dt
        spin = 0.0
        if jam[0] <= 0.0 and (jam[7] != 0.0 or _on_lane(F, x, y)):
            turn, spin = _squares(F, v, i)
            if abs(turn) > SQUARE:
                ux = uy = 0.0
            elif jam[7] != 0.0:
                uy = jam[7] * max(jam[7] * uy, TO_WALL if shifts else 0.0)
                ux = min(max(ux, -ENTERS), ENTERS) if shifts else ux
    else:
        jam[7] = 0.0
    return ux, uy, spin, False


# --- both passages ------------------------------------------------------------------------


@njit
def _gate(F, k):
    """(x0, y0, x1, y1) of trench or bump `k`, with what is before it."""
    n = F.lane.shape[0]
    if k < n:
        b = F.lane[k]
        return b[4] + b[8] - GATE_NEAR, b[5], b[6] - b[8] + GATE_NEAR, b[7]
    cx, cy, hx, hy = F.bump_box[k - n]
    return cx - hx - GATE_NEAR, cy - hy, cx + hx + GATE_NEAR, cy + hy


@njit
def _closes(gate, x, y, reach):
    """Whether a robot at (x, y) leaves no room for another beside it in the passage."""
    x0, y0, x1, y1 = gate
    if not (x0 - reach < x < x1 + reach and y0 - reach < y < y1 + reach):
        return False
    return y - reach - y0 < 2.0 * OUR_HALF > y1 - y - reach


@njit
def _watch_partners(v, F, i, ago, dt):
    """`ago`: s since a slow partner was at each passage. It runs faster once all are in sight."""
    for k in range(F.lane.shape[0] + F.bump_box.shape[0]):
        x0, y0, x1, y1 = _gate(F, k)
        there, hidden = False, False
        for j in range(v.n):
            if j == i or v.team[j] != v.team[i]:
                continue
            t = v.track[i, j]
            hidden |= t[0] > F.length + 2.0
            dx, dy = max(x0 - t[0], 0.0, t[0] - x1), max(y0 - t[1], 0.0, t[1] - y1)
            near = math.hypot(dx, dy) < OTHER + PARTNER_ERROR
            there |= near and math.hypot(t[2], t[3]) < PARTNER_SLOW
        ago[k] = 0.0 if there else ago[k] + (dt if hidden else CLEARS * dt)


@njit
def _other_closed(F, k, ago):
    n, x = F.lane.shape[0], _gate(F, k)[0]
    for q in range(n + F.bump_box.shape[0]):
        pair = q != k and (q < n) == (k < n) and abs(_gate(F, q)[0] - x) < 0.5
        if pair and ago[q] < PARTNER_S:
            return True
    return False


@njit
def _way_out(v, i, gate, reach, bump):
    """-1.0 or 1.0, the end of the passage to leave by. Nobody leaves over a bump."""
    low, high = v.x[i] - gate[0] + reach, gate[2] + reach - v.x[i]
    if bump:
        return 1.0 if high < low else -1.0
    behind = ahead = 0.0
    for j in range(v.n):
        dx, dy = v.track[i, j, 0] - v.x[i], v.track[i, j, 1] - v.y[i]
        if j != i and abs(dy) < 2.0 * OTHER:
            behind += -low - 2.0 * OTHER < dx < 0.0
            ahead += 0.0 < dx < high + 2.0 * OTHER
    if behind != ahead:
        return 1.0 if behind > ahead else -1.0
    return 1.0 if high - low < math.copysign(OUT_AHEAD, v.tx[i] - v.x[i]) else -1.0


@njit
def _own_reach(v, i):
    return OUR_HALF * (abs(math.cos(v.yaw[i])) + abs(math.sin(v.yaw[i]))) + OWN_ERROR


@njit
def leaves_by(v, F, out, i, ux):
    """In the passage that `open_gate` leaves, a robot sent at `ux` out of its other end by a later
    rule goes on that way."""
    inside = out[1] != 0.0 and _closes(_gate(F, int(out[3])), v.x[i], v.y[i], _own_reach(v, i))
    if inside and out[1] * ux < -0.5 * v.max_speed[i]:
        out[1] = -out[1]


@njit
def open_gate(v, F, out, ago, i, dt, ux, uy, spin):
    """(ux, uy, spin) of a robot that does not close both trenches or both bumps with a partner
    (G419): slow in one of them it leaves by the nearer end, and stays out until the other is open
    or the referee's count has run down. `out`: s both were closed, the way out or 0.0, s since it
    left, the passage, s until it may leave as often as at first."""
    _watch_partners(v, F, i, ago, dt)
    reach = _own_reach(v, i)
    out[4] = max(out[4] - dt, 0.0)
    if out[1] == 0.0:
        k = -1
        for q in range(F.lane.shape[0] + F.bump_box.shape[0]):
            if _closes(_gate(F, q), v.x[i], v.y[i], reach) and _other_closed(F, q, ago):
                k = q
        slow = math.hypot(v.vx[i], v.vy[i]) < OWN_SLOW
        out[0] = out[0] + dt if k >= 0 and slow else max(out[0] - 0.5 * dt, 0.0)
        if k < 0 or out[0] < BOTH_S or out[4] > OUT_EVERY:
            return ux, uy, spin
        out[1] = _way_out(v, i, _gate(F, k), reach, k >= F.lane.shape[0])
        out[2], out[3] = 0.0, k
        out[4] += OUT_EVERY
    k = int(out[3])
    gate = _gate(F, k)
    inside = _closes(gate, v.x[i], v.y[i], reach)
    out[0] += dt if inside else -0.5 * dt
    out[2] += dt
    if out[0] <= 0.0 or out[2] > OUT_MOST_S or not _other_closed(F, k, ago):
        out[:4] = 0.0
        return ux, uy, spin
    if inside:
        aside = 2.0 * (0.5 * (gate[1] + gate[3]) - v.y[i]) if k < F.lane.shape[0] else 0.0
        return out[1] * OUT_SPEED, min(max(aside, -OUT_ASIDE), OUT_ASIDE), 0.0
    return (0.0 if out[1] * ux < 0.0 else ux), uy, spin


# --- over a bump --------------------------------------------------------------------------


@njit
def _shut(v, F, i, line):
    """Whether a slow robot stands in or at every trench beside the bumps at x = `line`."""
    some = False
    for k in range(F.lane.shape[0]):
        b = F.lane[k]
        if not b[0] < line < b[2]:
            continue
        taken = False
        for j in range(v.n):
            t = v.track[i, j]
            if j == i or math.hypot(t[2], t[3]) > TAKEN_SPEED:
                continue
            dx = max(b[0] - t[0], 0.0, t[0] - b[2])
            dy = max(b[1] - t[1], 0.0, t[1] - b[3])
            taken |= math.hypot(dx, dy) < TAKEN_ROOM
        if not taken:
            return False
        some = True
    return some


@njit
def _pick_bump(v, F, i, line, way):
    """The bump at `line` that is nearest and has nobody on or beyond it, -1 for none, and where
    to start across it."""
    best, at, bx, by = 1e9, -1, 0.0, 0.0
    for z in range(F.bump_box.shape[0]):
        cx, cy, hx, hy = F.bump_box[z]
        if abs(cx - line) > 0.5:
            continue
        x0 = cx - way * (hx + OUR_HALF + BUMP_ROOM)
        side = max(hy - BUMP_SIDE, 0.0)
        y0 = min(max(v.y[i], cy - side), cy + side)
        x1 = cx + way * (hx + OUR_HALF + 0.6)
        clear = keepout_gap(F, x0, y0, 0.0, OUR_HALF) > 0.0
        for j in range(v.n):
            t = v.track[i, j]
            if j != i:
                clear &= _to_segment(t[0], t[1], x0, y0, x1, y0) > CLEAR_AHEAD
        d = math.hypot(x0 - v.x[i], y0 - v.y[i])
        if clear and d < best:
            best, at, bx, by = d, z, x0, y0
    return at, bx, by


@njit
def _between(v, F, i, gx):
    """The x of the first row of bumps between the robot and x = `gx`, NaN for none."""
    best, line = 1e9, math.nan
    for z in range(F.bump_box.shape[0]):
        cx = F.bump_box[z, 0]
        if (v.x[i] - cx) * (gx - cx) < 0.0 and abs(v.x[i] - cx) < best:
            best, line = abs(v.x[i] - cx), cx
    return line


@njit
def _give_back(v, F, A, w, i):
    A.over[w, i], A.shut[w, i], A.since_over[w, i] = FREE, 0, 0
    v.max_speed[i] = A.cap[w, i]
    gx, gy, stop, face = A.want[w, i]
    set_goal(v, F, A, w, i, gx, gy, stop > 0.5, face)
    A.due[w, i] = True


@njit
def way_round(v, F, A, w, i, ticks):
    """Sends the robot over a bump while its goal is on the far side and the trenches are shut."""
    gx = A.want[w, i, 0]
    A.since_over[w, i] += ticks
    if A.over[w, i] == CROSSING:
        cx, hx = F.bump_box[A.bump[w, i], 0], F.bump_box[A.bump[w, i], 2]
        way = 1.0 if A.start[w, i, 0] < cx else -1.0
        if way * (v.x[i] - cx) > hx + OUR_HALF or A.since_over[w, i] > GIVE_UP:
            _give_back(v, F, A, w, i)
        else:
            v.max_speed[i] = max(A.cap[w, i], CROSS_SPEED)
        return
    line = _between(v, F, i, gx)
    shut = not math.isnan(line) and _shut(v, F, i, line)
    A.shut[w, i] = min(max(A.shut[w, i] + (ticks if shut else -ticks), 0), SHUT_MOST)
    if A.over[w, i] == GOING:
        x0, y0 = A.start[w, i]
        turn = wrap(A.face[w, i] - v.yaw[i])
        if math.isnan(line) or A.shut[w, i] == 0 or A.since_over[w, i] > 2 * GIVE_UP:
            _give_back(v, F, A, w, i)
        elif abs(v.x[i] - x0) < 0.25 and abs(v.y[i] - y0) < 0.2 and abs(turn) < 0.12:
            way = 1.0 if x0 < line else -1.0
            if _pick_bump(v, F, i, line, way)[0] == A.bump[w, i]:
                A.over[w, i], A.since_over[w, i] = CROSSING, 0
                v.max_speed[i] = max(A.cap[w, i], CROSS_SPEED)
        return
    if A.shut[w, i] >= SHUT and not math.isnan(line):
        z, x0, y0 = _pick_bump(v, F, i, line, 1.0 if v.x[i] < line else -1.0)
        if z >= 0:
            A.over[w, i], A.since_over[w, i], A.bump[w, i] = GOING, 0, z
            A.start[w, i, 0], A.start[w, i, 1] = x0, y0
            A.ball[w, i] = -1
            set_goal(v, F, A, w, i, x0, y0, True, 0.0 if math.cos(v.yaw[i]) >= 0.0 else math.pi)


@njit
def lifts(v, A, w, i):
    """Whether the intake is up: lowered, it can hold the wheels off a bump's crest."""
    x0, y0 = A.start[w, i]
    at = A.over[w, i] == GOING and math.hypot(v.x[i] - x0, v.y[i] - y0) < 0.5
    return at or A.over[w, i] == CROSSING


@njit
def cross_command(v, F, A, w, i):
    way = 1.0 if A.start[w, i, 0] < F.bump_box[A.bump[w, i], 0] else -1.0
    aside = min(max(2.0 * (A.start[w, i, 1] - v.y[i]), -0.4), 0.4)
    return way * CROSS_SPEED, aside, TURN * wrap(A.face[w, i] - v.yaw[i])
