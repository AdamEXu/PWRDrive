"""Robots and balls of a whole match in one world: MuJoCo's contact model for the shapes it has.

A robot is a box on four soft wheels with an intake capsule, free to tilt; a ball is a sphere with
spin. Every contact is MuJoCo's: the same reference acceleration, impedance and pyramid of friction,
solved by Gauss-Seidel instead of Newton. `physics` still runs the command delay and the module
setpoints; the drive forces here add what tilt, bumps and lifted wheels do to them.

A ball that lies still sleeps, and one that touches nothing but the carpet is solved in closed form.
"""

from __future__ import annotations

import math
from collections import namedtuple

import numpy as np

from pwrdrive.jit_cache import nb

from . import match_shapes as sh
from . import physics as ph

njit = ph.njit
DT, G, SUBSTEPS = ph.DT, ph.G, ph.SUBSTEPS
FIELD, HELD, FLYING, WAITING, IN_HUB = range(5)
BALL_R = 0.075
MAX_ROBOTS = 8
MAX_NEAR = 32  # balls beside one ball
SHOT_OUT = 2.5  # m/s, balls staged inside a wall or each other
MAX_BOTS = 160  # balls beside one robot
MAX_ROWS = 12000
MAX_LOG = 160
BALL_MU = 0.6  # checked against the model in `match_field.body`
MAX_HITS = 24  # contacts of arms, kept for the damage to them
CELL = 0.3
ON_STRUCTURE, ON_ROBOT, BY_INTAKE, ON_BUMP = 1, 2, 4, 8  # Bots.touch
MOUTH_X = 0.8  # m ahead of the robot's centre, as far as our intake can touch a ball
STILL_V, STILL_TICKS = 0.004, 12
SWEEPS, ENOUGH = 60, 2e-5  # m/s

BOX, ARM, WHEEL, BALL = 0, 1, 2, 6  # WHEEL to WHEEL + 3
NEAR = 32  # boxes of the field one robot can be among
FLOOR = 1000  # what is hit: a box of the scene, the carpet, or a robot
STRUCTURE, BUMP, CURB, CEILING = range(4)
P_BOX, P_WHEEL, P_ARM, P_BALL, P_BALL_BOX, P_WHEEL_BOX, P_OUR_ARM, P_TWO_ARMS = range(8)

Bots = namedtuple(
    "Bots",
    "pos quat vel spin seen seen_z wheel_n frame_n frame_drag drag_at total touched support "
    "arm_pos arm_axis arm_on wheel_l ours roller roller_at roller_axis touch pairs hits hits_i "
    "hits_n "
    "was_pos was_quat was_vel was_spin",
)
Balls = namedtuple("Balls", "pos vel spin state owner still let_go")
Scene = namedtuple(
    "Scene", "pos half rot robot arm kind low high first boxes nx ny",
)  # fmt: skip
# contact: solref time constant and damping ratio, solimp dmin dmax width, friction, by P_*
Body = namedtuple(
    "Body",
    "half centre wheel_r wheel_z arm_r arm_half cg rest lever ceiling up_floor up_full up_zero "
    "tipped bump_mu drag_at_contact tilt_moi contact ball_m ball_i ball_damping reach roller grip",
)
# our intake: what its roller and side plates do to a ball, `core.our_intake`
Grip = namedtuple(
    "Grip",
    "half_width radius plate_x plate_r surface reverse force mass stiffness damping friction "
    "centring band plate_k contact_m",
)
Work = namedtuple(
    "Work",
    "bodies rows U inv_m inv_i index awake busy near near_n near_l pushed push_n push_l fixed "
    "fixed_l head after pts box R log log_i old old_i queue speed counts mouth mouth_n outside "
    "moved looked pair pair_of pair_seen floor_l",
)


def work(balls: int) -> Work:
    n, f, i = balls + MAX_ROBOTS, np.zeros, np.int64
    return Work(
        bodies=f((MAX_ROWS, 2), i), rows=f((MAX_ROWS, 14)), U=f((n, 6)), inv_m=f(n),
        inv_i=f((n, 3)), index=f(balls, i), awake=f(balls, i), busy=f(balls, bool),
        near=f((balls, MAX_NEAR), i), near_n=f(balls, i), near_l=f((balls, MAX_NEAR, 4)),
        pushed=f((MAX_ROBOTS, MAX_BOTS), i), push_n=f(MAX_ROBOTS, i),
        push_l=f((MAX_ROBOTS, MAX_BOTS)), fixed=f((balls, 3), i), fixed_l=f((balls, 3, 4)),
        head=f(64 * 32, i), after=f(balls, i), pts=f((24, 7)), box=sh.scratch(),
        R=f((MAX_ROBOTS, 9)), log=f((MAX_LOG, 8)), log_i=f((MAX_LOG, 6), i), old=f((MAX_LOG, 8)),
        old_i=f((MAX_LOG, 6), i), queue=f(balls, i), speed=f(balls), counts=f(8, i),
        mouth=f((MAX_ROBOTS, MAX_BOTS), i), mouth_n=f(MAX_ROBOTS, i), outside=f((n, 6)),
        moved=f(n, i), looked=f(MAX_ROWS, i), pair=f((MAX_ROWS, 23)), pair_of=f((MAX_ROWS, 2), i),
        pair_seen=f(MAX_ROWS, i), floor_l=f((balls, 4)),
    )  # fmt: skip


# --- contact rows ----------------------------------------------------------------------


# Numba copies a whole namedtuple for every call, so what is called per contact gets a small one.
Rows = namedtuple("Rows", "rows bodies U R inv_m inv_i pair pair_of")
Log = namedtuple("Log", "pts log log_i old old_i counts")


@njit
def _row(W, k, a, b, n, dx, dy, dz, ax, ay, az, bx, by, bz, soft, damp, spring, warm):
    """Row k: direction d, felt at arm a of body a and arm b of body b. W.U is still the velocity
    before this step's forces."""
    q, U = W.rows[k], W.U
    W.bodies[k, 0], W.bodies[k, 1] = a, b
    q[0], q[1], q[2] = dx, dy, dz
    dd = dx * dx + dy * dy + dz * dz
    eff = speed = 0.0
    if a >= 0:
        x, y, z = ay * dz - az * dy, az * dx - ax * dz, ax * dy - ay * dx
        if a < n:
            x, y, z = sh.to_local(W.R[a], x, y, z)
        q[3], q[4], q[5] = x, y, z
        i, u = W.inv_i[a], U[a]
        eff += W.inv_m[a] * dd + i[0] * x * x + i[1] * y * y + i[2] * z * z
        speed -= dx * u[0] + dy * u[1] + dz * u[2] + x * u[3] + y * u[4] + z * u[5]
    if b >= 0:
        x, y, z = by * dz - bz * dy, bz * dx - bx * dz, bx * dy - by * dx
        if b < n:
            x, y, z = sh.to_local(W.R[b], x, y, z)
        q[6], q[7], q[8] = x, y, z
        i, u = W.inv_i[b], U[b]
        eff += W.inv_m[b] * dd + i[0] * x * x + i[1] * y * y + i[2] * z * z
        speed += dx * u[0] + dy * u[1] + dz * u[2] + x * u[3] + y * u[4] + z * u[5]
    q[9], q[10], q[11] = 1.0 / (eff + soft), soft, speed - DT * (damp * speed + spring)
    q[12], q[13] = warm, eff


@njit
def impedance(s, gap):
    z = min(-gap / s[4], 1.0)
    return s[2] + (s[3] - s[2]) * (2.0 * z * z if z < 0.5 else 1.0 - 2.0 * (1.0 - z) ** 2)


@njit
def tangents(nx, ny, nz):
    """MuJoCo's own choice; the pyramid has corners, so it matters."""
    if -0.5 < ny < 0.5:
        x, y, z = -ny * nx, 1.0 - ny * ny, -ny * nz
    else:
        x, y, z = -nz * nx, -nz * ny, 1.0 - nz * nz
    s = 1.0 / math.sqrt(x * x + y * y + z * z)
    x, y, z = x * s, y * s, z * s
    return x, y, z, ny * z - nz * y, nz * x - nx * z, nx * y - ny * x


@njit
def _contact(W, k, a, b, n, tran, c, xa, xb, s, warm):
    """The rows of contact `c` between bodies centred at xa and xb."""
    if k + 4 > MAX_ROWS:
        return k
    px, py, pz, nx, ny, nz, gap = c[0], c[1], c[2], c[3], c[4], c[5], c[6]
    ax, ay, az, bx, by, bz = px - xa[0], py - xa[1], pz - xa[2], px - xb[0], py - xb[1], pz - xb[2]
    imp = impedance(s, gap)
    soft = (1.0 - imp) / imp * tran
    damp, spring = 2.0 / (s[3] * s[0]), imp * gap / (s[3] * s[0] * s[1]) ** 2
    mu = s[5]
    if mu <= 0.0:
        _row(W, k, a, b, n, nx, ny, nz, ax, ay, az, bx, by, bz, soft, damp, spring, warm[0])
        return k + 1
    soft *= 2.0 * mu * mu * (1.0 + mu * mu)
    x, y, z, u, v, w = tangents(nx, ny, nz)
    for j in range(4):
        m = mu if j % 2 == 0 else -mu
        tx, ty, tz = (x, y, z) if j < 2 else (u, v, w)
        _row(W, k + j, a, b, n, nx + m * tx, ny + m * ty, nz + m * tz, ax, ay, az, bx, by, bz,
             soft, damp, spring, warm[j])  # fmt: skip
    return k + 4


@njit
def _pair(W, m, a, b, tran, nx, ny, nz, gap, ra, rb, im, ii, s, warm):
    """Contact m, of two balls or of one and something fixed (-1). `ra`, `rb`: from the middle of
    each to the contact. The four rows of MuJoCo's pyramid share one relative velocity, and
    pushing along one of them turns neither ball about the others."""
    if m >= MAX_ROWS:
        return m
    U, C = W.U, W.pair
    imp = impedance(s, gap)
    mu = s[5]
    soft = (1.0 - imp) / imp * tran * 2.0 * mu * mu * (1.0 + mu * mu)
    keep = 1.0 - DT * 2.0 / (s[3] * s[0])
    push = DT * imp * gap / (s[3] * s[0] * s[1]) ** 2
    x, y, z, u, v, w = tangents(nx, ny, nz)
    vx = vy = vz = wx = wy = wz = stiff = turn = 0.0
    if b >= 0:
        vx, vy, vz = U[b, 0], U[b, 1], U[b, 2]
        wx, wy, wz = rb * U[b, 3], rb * U[b, 4], rb * U[b, 5]
        stiff += im
        turn += rb * rb * ii
    if a >= 0:
        vx, vy, vz = vx - U[a, 0], vy - U[a, 1], vz - U[a, 2]
        wx, wy, wz = wx + ra * U[a, 3], wy + ra * U[a, 4], wz + ra * U[a, 5]
        stiff += im
        turn += ra * ra * ii
    vx, vy, vz = vx - wy * nz + wz * ny, vy - wz * nx + wx * nz, vz - wx * ny + wy * nx
    vn = keep * (vx * nx + vy * ny + vz * nz) - push
    vs, vt = keep * mu * (vx * x + vy * y + vz * z), keep * mu * (vx * u + vy * v + vz * w)
    turn = mu * (stiff + turn)
    W.pair_of[m, 0], W.pair_of[m, 1] = a, b
    C[m, 0], C[m, 1], C[m, 2] = nx, ny, nz
    C[m, 3], C[m, 4], C[m, 5] = x, y, z
    C[m, 6], C[m, 7], C[m, 8] = u, v, w
    C[m, 9], C[m, 10], C[m, 11], C[m, 12] = ra, rb, stiff, turn
    C[m, 13], C[m, 14] = soft, 1.0 / (stiff + mu * turn + soft)
    C[m, 15], C[m, 16], C[m, 17], C[m, 18] = vn + vs, vn - vs, vn + vt, vn - vt
    for j in range(4):
        C[m, 19 + j] = warm[j]
    return m + 1


@njit
def _push(U, C, m, a, b, fn, fs, ft, im, ii):
    """Impulse (normal, two tangents) of contact m on its balls."""
    nx, ny, nz = C[m, 0], C[m, 1], C[m, 2]
    x = fs * C[m, 3] + ft * C[m, 6]
    y = fs * C[m, 4] + ft * C[m, 7]
    z = fs * C[m, 5] + ft * C[m, 8]
    tx, ty, tz = ii * (ny * z - nz * y), ii * (nz * x - nx * z), ii * (nx * y - ny * x)
    x, y, z = im * (x + fn * nx), im * (y + fn * ny), im * (z + fn * nz)
    if a >= 0:
        q = C[m, 9]
        U[a, 0] -= x
        U[a, 1] -= y
        U[a, 2] -= z
        U[a, 3] -= q * tx
        U[a, 4] -= q * ty
        U[a, 5] -= q * tz
    if b >= 0:
        q = C[m, 10]
        U[b, 0] += x
        U[b, 1] += y
        U[b, 2] += z
        U[b, 3] -= q * tx
        U[b, 4] -= q * ty
        U[b, 5] -= q * tz


@njit
def solve(W, rows, bodies, pairs):
    """Every impulse f >= 0 obeys J u + R f = target. A row is left alone while neither of its
    bodies has moved since it was last looked at, so what has settled costs next to nothing."""
    _solve(W.rows, W.U, W.bodies, W.inv_m, W.inv_i, W.moved, W.looked, rows, bodies, W.counts,
           W.pair, W.pair_of, W.pair_seen, pairs)  # fmt: skip


@njit
def _solve(Q, U, who, inv_m, inv_i, moved, looked, rows, bodies, counts, C, of, seen, pairs):
    now = 1
    im = ii = mu = 0.0
    if pairs:
        b = max(of[0, 0], of[0, 1])
        im, ii, mu = inv_m[b], inv_i[b, 0], BALL_MU
    for b in range(bodies):
        moved[b] = 1
    for sweep in range(SWEEPS + 1):
        still = True
        for j in range(rows):
            k = j if sweep % 2 else rows - 1 - j
            a, b = who[k, 0], who[k, 1]
            f = Q[k, 12]
            if sweep == 0:
                looked[k] = 0
                d = f
                if f == 0.0:
                    continue
            else:
                last = looked[k]
                if (a < 0 or moved[a] <= last) and (b < 0 or moved[b] <= last):
                    continue
                v = 0.0
                if b >= 0:
                    v += (Q[k, 0] * U[b, 0] + Q[k, 1] * U[b, 1] + Q[k, 2] * U[b, 2]
                          + Q[k, 6] * U[b, 3] + Q[k, 7] * U[b, 4] + Q[k, 8] * U[b, 5])  # fmt: skip
                if a >= 0:
                    v -= (Q[k, 0] * U[a, 0] + Q[k, 1] * U[a, 1] + Q[k, 2] * U[a, 2]
                          + Q[k, 3] * U[a, 3] + Q[k, 4] * U[a, 4] + Q[k, 5] * U[a, 5])  # fmt: skip
                new = max(f + (Q[k, 11] - v - Q[k, 10] * f) * Q[k, 9], 0.0)
                d = new - f
                counts[4] += 1
                now += 1
                looked[k] = now
                if d == 0.0:
                    continue
                Q[k, 12] = new
                if abs(d) * Q[k, 13] > ENOUGH:
                    still = False
                    now += 1
                    if a >= 0:
                        moved[a] = now
                    if b >= 0:
                        moved[b] = now
                    looked[k] = now
            if a >= 0:
                g = inv_m[a] * d
                U[a, 0] -= g * Q[k, 0]
                U[a, 1] -= g * Q[k, 1]
                U[a, 2] -= g * Q[k, 2]
                U[a, 3] -= d * inv_i[a, 0] * Q[k, 3]
                U[a, 4] -= d * inv_i[a, 1] * Q[k, 4]
                U[a, 5] -= d * inv_i[a, 2] * Q[k, 5]
            if b >= 0:
                g = inv_m[b] * d
                U[b, 0] += g * Q[k, 0]
                U[b, 1] += g * Q[k, 1]
                U[b, 2] += g * Q[k, 2]
                U[b, 3] += d * inv_i[b, 0] * Q[k, 6]
                U[b, 4] += d * inv_i[b, 1] * Q[k, 7]
                U[b, 5] += d * inv_i[b, 2] * Q[k, 8]
        for j in range(pairs):
            m = j if sweep % 2 else pairs - 1 - j
            a, b = of[m, 0], of[m, 1]
            f0, f1, f2, f3 = C[m, 19], C[m, 20], C[m, 21], C[m, 22]
            if sweep == 0:
                seen[m] = 0
                if f0 + f1 + f2 + f3 > 0.0:
                    _push(U, C, m, a, b, f0 + f1 + f2 + f3, mu * (f0 - f1), mu * (f2 - f3), im, ii)
                continue
            last = seen[m]
            if (a < 0 or moved[a] <= last) and (b < 0 or moved[b] <= last):
                continue
            counts[5] += 1
            nx, ny, nz = C[m, 0], C[m, 1], C[m, 2]
            vx = vy = vz = wx = wy = wz = 0.0
            if b >= 0:
                q = C[m, 10]
                vx, vy, vz = U[b, 0], U[b, 1], U[b, 2]
                wx, wy, wz = q * U[b, 3], q * U[b, 4], q * U[b, 5]
            if a >= 0:
                q = C[m, 9]
                vx, vy, vz = vx - U[a, 0], vy - U[a, 1], vz - U[a, 2]
                wx, wy, wz = wx + q * U[a, 3], wy + q * U[a, 4], wz + q * U[a, 5]
            vx, vy, vz = vx - wy * nz + wz * ny, vy - wz * nx + wx * nz, vz - wx * ny + wy * nx
            vn = vx * nx + vy * ny + vz * nz
            vs = mu * (vx * C[m, 3] + vy * C[m, 4] + vz * C[m, 5])
            vt = mu * (vx * C[m, 6] + vy * C[m, 7] + vz * C[m, 8])
            stiff, turn, soft, inv = C[m, 11], mu * C[m, 12], C[m, 13], C[m, 14]
            top = 0.0
            for _ in range(2):
                d = max(f0 + (C[m, 15] - vn - vs - soft * f0) * inv, 0.0) - f0
                f0, vn, vs, top = f0 + d, vn + stiff * d, vs + turn * d, max(top, abs(d))
                d = max(f1 + (C[m, 16] - vn + vs - soft * f1) * inv, 0.0) - f1
                f1, vn, vs, top = f1 + d, vn + stiff * d, vs - turn * d, max(top, abs(d))
                d = max(f2 + (C[m, 17] - vn - vt - soft * f2) * inv, 0.0) - f2
                f2, vn, vt, top = f2 + d, vn + stiff * d, vt + turn * d, max(top, abs(d))
                d = max(f3 + (C[m, 18] - vn + vt - soft * f3) * inv, 0.0) - f3
                f3, vn, vt, top = f3 + d, vn + stiff * d, vt - turn * d, max(top, abs(d))
            now += 1
            seen[m] = now
            d0, d1, d2, d3 = f0 - C[m, 19], f1 - C[m, 20], f2 - C[m, 21], f3 - C[m, 22]
            if top == 0.0:
                continue
            C[m, 19], C[m, 20], C[m, 21], C[m, 22] = f0, f1, f2, f3
            _push(U, C, m, a, b, d0 + d1 + d2 + d3, mu * (d0 - d1), mu * (d2 - d3), im, ii)
            if top > ENOUGH * inv:
                still = False
                now += 1
                if a >= 0:
                    moved[a] = now
                if b >= 0:
                    moved[b] = now
        if still and sweep:
            break
    counts[1] += sweep


# --- the drivetrain ---------------------------------------------------------------------


@njit
def _cell(Q, x, y):
    cx = min(max(int((x + 0.3) / CELL), 0), Q.nx - 1)
    cy = min(max(int((y + 0.3) / CELL), 0), Q.ny - 1)
    return cx * Q.ny + cy


@njit
def terrain(Q, x, y, top):
    """Height of the highest surface under `top`, as MuJoCo's ray down from there finds it."""
    best = 0.0
    c = _cell(Q, x, y)
    for at in range(Q.first[c], Q.first[c + 1]):
        o = Q.boxes[at]
        if x < Q.low[o, 0] or x > Q.high[o, 0] or y < Q.low[o, 1] or y > Q.high[o, 1]:
            continue
        nx, nz = Q.rot[o, 2], Q.rot[o, 8]
        if nx == 0.0:
            z = Q.pos[o, 2] + Q.half[o, 2]
        else:
            z = Q.pos[o, 2] + (Q.half[o, 2] - nx * (x - Q.pos[o, 0])) / nz
            if (
                abs((x - Q.pos[o, 0]) * Q.rot[o, 0] + (z - Q.pos[o, 2]) * Q.rot[o, 6])
                > Q.half[o, 0]
            ):
                continue
        if z <= top:
            best = max(best, z)
    return best


@njit
def _supported(B, M, D, Q, w, i):
    R = B.seen[w, i]
    for m in range(4):
        rx, ry = M.arm * (1 if m < 2 else -1), M.arm * (1 if m % 2 == 0 else -1)
        x, y, z = sh.to_world(R, rx, ry, -D.rest)
        x, y, z = B.seen_z[w, i, 0] + x, B.seen_z[w, i, 1] + y, B.seen_z[w, i, 2] + z
        gap = z - terrain(Q, x, y, z + 0.35)
        B.support[w, i, m] = ph.clip(1.0 - (gap - 0.002) / 0.005, 0.0, 1.0)


@njit
def _begin(S, P, M, B, D, Q, w, i, cmd, held):
    """What the robot's code does once a tick, on the attitude MuJoCo last computed."""
    R = B.seen[w, i]
    yaw = S.pose[w, i, 2]
    S.pose[w, i, 2] = math.atan2(R[3], R[0])
    ph._command(S, P, M, w, i, cmd, held)
    upright = ph.clip((R[8] - D.up_zero) / (D.up_full - D.up_zero), 0.0, 1.0)
    if upright < 1.0 and not S.held[w, i]:
        x, y, z = S.eff[w, i]
        S.eff[w, i, 0], S.eff[w, i, 1], S.eff[w, i, 2] = x * upright, y * upright, z * upright
        ph.setpoints(S, M, w, i)
        S.eff[w, i, 0], S.eff[w, i, 1], S.eff[w, i, 2] = x, y, z
    # Told to drive exactly across its wheels, a module in MuJoCo turns towards the command and does
    # not reverse instead; here the last bits of the yaw would choose.
    for m in range(4):
        off = abs(ph.wrap(S.set_az[w, i, m] - S.az[w, i, m]))
        if S.set_v[w, i, m] < 0.0 and abs(off - 0.5 * math.pi) < 1e-7:
            S.set_az[w, i, m] = ph.wrap(S.set_az[w, i, m] + math.pi)
            S.set_v[w, i, m] = -S.set_v[w, i, m]
    S.pose[w, i, 2] = yaw
    _supported(B, M, D, Q, w, i)


@njit
def _drive(S, P, M, B, D, w, i, out):
    """World force (2,) and torque (3,) of the drivetrain, `core.drivetrain._apply_module`."""
    R = B.seen[w, i]
    up = R[8]
    upright = ph.clip((up - D.up_zero) / (D.up_full - D.up_zero), 0.0, 1.0)
    weight = P.mass[w, i] * G
    down, wheels = 0.0, 0.0
    square = True
    for m in range(4):
        down += B.support[w, i, m]
        wheels += B.wheel_n[w, i, m]
        square &= B.support[w, i, m] >= 1.0
    normal = 0.0
    if B.touched[w, i] or B.seen_z[w, i, 2] <= D.rest + 0.03:
        floor = weight * up if up >= D.up_floor and square else 0.0
        total = B.total[w, i]
        normal = floor if total < floor else min(total, D.ceiling * weight)
    all_ = wheels + B.frame_n[w, i]
    on_frame = B.frame_n[w, i] / all_ if all_ > 1e-9 else 0.0
    c, s = R[0], R[3]
    h = math.hypot(c, s)
    c, s = (c / h, s / h) if h > 1e-9 else (1.0, 0.0)
    vx, vy, om = B.vel[w, i, 0], B.vel[w, i, 1], B.spin[w, i, 2]
    bx, by = c * vx + s * vy, -s * vx + c * vy
    drag = 0.25 * (1.0 - upright) * D.tipped * weight if normal > 0.0 and upright < 1.0 else 0.0
    share = 4.0 * (1.0 - on_frame) / down if down > 1e-9 else 0.0
    vb = S.vbus[w, i]
    p_lim = M.supply * vb
    fx = fy = tx = ty = tz = draw = caps = 0.0
    for m in range(4):
        rx, ry = M.arm * (1 if m < 2 else -1), M.arm * (1 if m % 2 == 0 else -1)
        cap = 0.25 * P.cof[w, i] * normal * upright * B.support[w, i, m] * share + drag
        caps += cap
        err = ph.wrap(S.set_az[w, i, m] - S.az[w, i, m])
        if abs(err) >= M.steer_dead:
            step = err * (1.0 - math.exp(-P.steer_k[w, i, m] * DT))
            S.az[w, i, m] = ph.wrap(
                S.az[w, i, m] + ph.clip(step, -M.steer_cap * DT, M.steer_cap * DT)
            )
        th = S.az[w, i, m] + P.offset[w, i, m]
        ca, sa = math.cos(th), math.sin(th)
        gx, gy = bx - om * ry, by + om * rx
        roll, side = gx * ca + gy * sa, gy * ca - gx * sa
        want = S.set_v[w, i, m]
        bemf = M.volts_per_mps * roll
        volts = ph.clip(M.kv * want + M.kp * (want - roll), -vb, vb)
        amps = ph.clip((volts - bemf) / M.resistance, -M.stator, M.stator)
        applied = bemf + amps * M.resistance
        if amps * applied > p_lim:
            sg = 1.0 if amps > 0.0 else -1.0
            b = bemf * sg
            amps = ph.clip(
                sg * (-b + math.sqrt(b * b + 4.0 * M.resistance * p_lim)) * 0.5 / M.resistance,
                -M.stator, M.stator,
            )  # fmt: skip
            applied = bemf + amps * M.resistance
        if S.brown[w, i]:
            amps, applied = 0.0, bemf
        draw += amps * applied
        along = ph.clip(P.efficiency[w, i, m] * M.newton_per_amp * amps, -cap, cap)
        rest = math.sqrt(max(cap * cap - along * along, 0.0))
        across = ph.clip(-M.lateral * side, -rest, rest)
        px, py = along * ca - across * sa, along * sa + across * ca
        px, py = c * px - s * py, s * px + c * py
        ax, ay, az = sh.to_world(R, rx, ry, -D.cg)
        fx += px
        fy += py
        tx -= az * py
        ty += az * px
        tz += ax * py - ay * px
    load = draw / max(vb, 1e-6) + (0.0 if S.brown[w, i] else P.amps[w, i])
    goal = ph.clip(P.voc[w, i] - P.rpack[w, i] * load, 0.0, M.ceiling)
    S.vbus[w, i] += min(1.0, DT / M.tau) * (goal - vb)
    if S.vbus[w, i] < M.floor:
        S.brown[w, i] = True
    if S.vbus[w, i] >= M.v_recover:
        S.recover[w, i] += DT
        if S.recover[w, i] >= M.t_recover:
            S.brown[w, i] = False
    else:
        S.recover[w, i] = 0.0
    f, t = math.hypot(fx, fy), abs(tz)
    k = min(caps / f if f > caps else 1.0, caps * D.lever / t if t > caps * D.lever else 1.0)
    fx, fy, tx, ty, tz = fx * k, fy * k, tx * k, ty * k, tz * k
    brake = B.frame_drag[w, i] * upright if normal > 0.0 else 0.0
    if brake > 0.0:
        v = math.hypot(vx, vy)
        f = min(brake, P.mass[w, i] * v / DT) / max(v, 1e-6)
        px, py = -f * vx, -f * vy
        ax, ay, az = B.drag_at[w, i]
        fx += px
        fy += py
        tx -= az * py
        ty += az * px
        t = min(brake * D.lever, P.moi[w, i] * abs(om) / DT)
        tz += ax * py - ay * px - t * om / max(abs(om), 1e-6)
    out[0], out[1], out[2], out[3], out[4] = fx, fy, tx, ty, tz


# --- which balls take part ---------------------------------------------------------------


@njit
def _gather(B, F, Q, D, W, w, n, least):
    """The balls that move or may be moved in this tick, and who is near whom. `least`: the speed
    to allow for at the least, as balls set down inside a wall shoot out of it."""
    P = F.state.shape[1]
    cells = Q.nx * Q.ny
    for c in range(cells):
        W.head[c] = -1
    todo = 0
    for b in range(P):
        W.index[b] = -1
        if F.state[w, b] != FIELD:
            continue
        x, y = F.pos[w, b, 0], F.pos[w, b, 1]
        c = _cell(Q, x, y)
        W.after[b], W.head[c] = W.head[c], b
        if F.still[w, b] < STILL_TICKS:
            v = F.vel[w, b]
            W.speed[b] = max(math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]), least)
            W.index[b] = todo
            W.queue[todo] = b
            todo += 1
    for i in range(n):
        x, y = B.pos[w, i, 0], B.pos[w, i, 1]
        fast = math.hypot(B.vel[w, i, 0], B.vel[w, i, 1]) + D.reach * abs(B.spin[w, i, 2])
        r = D.reach + BALL_R + 0.02 + 0.02 * fast
        ours = B.ours[w, i]
        if ours:
            r = max(r, math.hypot(MOUTH_X, D.grip.half_width + 0.12) + 0.02 * fast)
        m = k = 0
        x0, x1 = _cell(Q, x - r - 0.1, 0.0) // Q.ny, _cell(Q, x + r + 0.1, 0.0) // Q.ny
        y0, y1 = _cell(Q, 0.0, y - r - 0.1) % Q.ny, _cell(Q, 0.0, y + r + 0.1) % Q.ny
        for cx in range(x0, x1 + 1):
            for cy in range(y0, y1 + 1):
                b = W.head[cx * Q.ny + cy]
                while b >= 0:
                    own = W.speed[b] if W.index[b] >= 0 else 0.0
                    s = r + 0.02 * own
                    dx, dy = F.pos[w, b, 0] - x, F.pos[w, b, 1] - y
                    if dx * dx + dy * dy < s * s and m < MAX_BOTS:
                        lx, ly, lz = sh.to_local(
                            B.seen[w, i], dx, dy, F.pos[w, b, 2] - B.pos[w, i, 2]
                        )
                        move = 0.02 * (fast + own)
                        slack = BALL_R + 0.02 + move
                        close = (abs(lx) < D.half[0] + slack and abs(ly) < D.half[1] + slack
                                 and abs(lz) < D.half[2] + slack + 0.06)  # fmt: skip
                        mouth = (ours and k < MAX_BOTS and not F.let_go[w, b]
                                 and 0.3 - move < lx < MOUTH_X + move
                                 and abs(ly) < D.grip.half_width + 0.12 + move)  # fmt: skip
                        if close or mouth:
                            if W.index[b] < 0:
                                W.speed[b] = 0.0
                                W.index[b] = todo
                                W.queue[todo] = b
                                todo += 1
                            W.speed[b] = max(own, 1.5 * fast)
                        if close:
                            W.pushed[i, m] = b
                            W.push_l[i, m] = 0.0
                            m += 1
                        if mouth:
                            W.mouth[i, k] = b
                            k += 1
                    b = W.after[b]
        W.push_n[i], W.mouth_n[i] = m, k
    F.let_go[w, :] = False
    at = 0
    while at < todo:
        b = W.queue[at]
        at += 1
        m = 0
        x, y, z = F.pos[w, b]
        mine = W.speed[b]
        ring = 1 if mine < 5.0 else 2
        c = _cell(Q, x, y)
        cx, cy = c // Q.ny, c % Q.ny
        for ix in range(max(cx - ring, 0), min(cx + ring, Q.nx - 1) + 1):
            for iy in range(max(cy - ring, 0), min(cy + ring, Q.ny - 1) + 1):
                o = W.head[ix * Q.ny + iy]
                while o >= 0:
                    if o != b:
                        dx, dy, dz = F.pos[w, o, 0] - x, F.pos[w, o, 1] - y, F.pos[w, o, 2] - z
                        d2 = dx * dx + dy * dy + dz * dz
                        asleep = W.index[o] < 0
                        r = 2.0 * BALL_R + 0.004 + 0.02 * (mine + (0.0 if asleep else W.speed[o]))
                        if d2 < r * r:
                            if asleep and mine > 0.02:
                                W.speed[o] = 0.7 * mine
                                W.index[o] = todo
                                W.queue[todo] = o
                                todo += 1
                                asleep = False
                            if (asleep or b < o) and m < MAX_NEAR:
                                W.near[b, m] = o
                                for j in range(4):
                                    W.near_l[b, m, j] = 0.0
                                m += 1
                            elif not asleep and W.speed[o] < 0.5 * mine:
                                W.speed[o] = 0.5 * mine
                    o = W.after[o]
        W.near_n[b] = m
        for j in range(3):
            W.fixed[b, j] = -1
        for j in range(4):
            W.floor_l[b, j] = 0.0
    return todo


# --- one step --------------------------------------------------------------------------


@njit
def _remember(W, a, b, sa, sb, geom, c, olds):
    """The impulse this contact had a step ago, and the way to file it for the next."""
    for k in range(olds):
        i, f = W.old_i[k], W.old[k]
        if (i[0] == a and i[1] == b and i[2] == sa and i[3] == sb and i[4] == geom
                and abs(f[0] - c[0]) + abs(f[1] - c[1]) + abs(f[2] - c[2]) < 0.05):  # fmt: skip
            i[0] = -9
            return f[7]
    return 0.0


@njit
def _log(W, A, table, k, a, b, n, xa, xb, sa, sb, geom, kind, tran, count, olds):
    """Rows and log entries for the contacts in W.pts between robots, or a robot and the field."""
    warm = np.empty(1)
    for q in range(count):
        c = W.pts[q]
        L = W.counts[0]
        warm[0] = _remember(W, a, b, sa, sb, geom, c, olds)
        if L < MAX_LOG:
            i = W.log_i[L]
            i[0], i[1], i[2], i[3], i[4], i[5] = a, b, sa, sb, geom, k
            W.log[L, :7] = c
            W.counts[0] = L + 1
        k = _contact(A, k, a, b, n, tran, c, xa, xb, table[kind], warm)
    return k


@njit
def _arm(B, w, i):
    return P_OUR_ARM if B.ours[w, i] else P_ARM


@njit
def _robots(B, D, Q, W, A, w, n, k, olds, near_fixed, near_n):
    """Contacts of robots with the carpet, the field and each other."""
    L = Log(W.pts, W.log, W.log_i, W.old, W.old_i, W.counts)
    o0 = np.zeros(3)
    warm = np.empty(1)
    centre, arm = np.empty((MAX_ROBOTS, 3)), np.empty((MAX_ROBOTS, 3))
    axis = np.empty((MAX_ROBOTS, 3))
    for i in range(n):
        R, x = W.R[i], B.pos[w, i]
        centre[i] = sh.to_world(R, D.centre[0], D.centre[1], D.centre[2])
        arm[i] = sh.to_world(R, B.arm_pos[w, i, 0], B.arm_pos[w, i, 1], B.arm_pos[w, i, 2])
        axis[i] = sh.to_world(R, B.arm_axis[w, i, 0], B.arm_axis[w, i, 1], B.arm_axis[w, i, 2])
        centre[i] += x
        arm[i] += x
        tran = W.inv_m[i]
        for m in range(4):
            px, py, pz = sh.to_world(
                R, D.wheel_z[1] * (1 if m < 2 else -1), D.wheel_z[1] * (1 if m % 2 == 0 else -1),
                D.wheel_z[0],
            )  # fmt: skip
            px, py, pz = x[0] + px, x[1] + py, x[2] + pz
            if pz < D.wheel_r:
                gap = pz - D.wheel_r
                sh.put(W.pts, 0, px, py, 0.5 * gap, 0.0, 0.0, 1.0, gap)
                warm[0] = B.wheel_l[w, i, m]
                c = W.counts[0]
                if c < MAX_LOG:
                    g = W.log_i[c]
                    g[0], g[1], g[2], g[3], g[4], g[5] = -1, i, 0, WHEEL + m, FLOOR, k
                    W.log[c, :7] = W.pts[0]
                    W.counts[0] = c + 1
                k = _contact(A, k, -1, i, n, tran, W.pts[0], o0, x, D.contact[P_WHEEL], warm)
            else:
                B.wheel_l[w, i, m] = 0.0
            for j in range(near_n[i]):
                o = near_fixed[i, j]
                if not Q.robot[o] or pz - D.wheel_r > Q.high[o, 2]:
                    continue
                c = sh.sphere_box(px, py, pz, D.wheel_r, Q.pos[o], Q.rot[o], Q.half[o], W.pts, 0)
                if c:
                    k = _log(
                        L, A, D.contact, k, i, -1, n, x, o0, WHEEL + m, 0, o, P_WHEEL, tran, c, olds
                    )
        low = centre[i, 2] - (abs(R[6]) * D.half[0] + abs(R[7]) * D.half[1] + abs(R[8]) * D.half[2])
        if low < 0.0:
            c = sh.box_floor(centre[i], R, D.half, W.pts, 0)
            if c:
                k = _log(L, A, D.contact, k, -1, i, n, o0, x, 0, BOX, FLOOR, P_BOX, tran, c, olds)
        ex = abs(R[0]) * D.half[0] + abs(R[1]) * D.half[1] + abs(R[2]) * D.half[2]
        ey = abs(R[3]) * D.half[0] + abs(R[4]) * D.half[1] + abs(R[5]) * D.half[2]
        ez = centre[i, 2] - low
        for j in range(near_n[i]):
            o = near_fixed[i, j]
            lo, hi = Q.low[o], Q.high[o]
            if (Q.robot[o] and centre[i, 0] - ex < hi[0] and centre[i, 0] + ex > lo[0]
                    and centre[i, 1] - ey < hi[1] and centre[i, 1] + ey > lo[1]
                    and centre[i, 2] - ez < hi[2] and centre[i, 2] + ez > lo[2]):  # fmt: skip
                c = sh.box_box(centre[i], R, D.half, Q.pos[o], Q.rot[o], Q.half[o], W.pts, 0, W.box)
                if c:
                    k = _log(L, A, D.contact, k, i, -1, n, x, o0, BOX, 0, o, P_BOX, tran, c, olds)
            if Q.arm[o] and B.arm_on[w, i]:
                c = sh.capsule_box(arm[i], axis[i], D.arm_half, D.arm_r, Q.pos[o], Q.rot[o],
                                   Q.half[o], W.pts, 0)  # fmt: skip
                if c:
                    k = _log(
                        L, A, D.contact, k, i, -1, n, x, o0, ARM, 0, o, _arm(B, w, i), tran, c, olds
                    )
        for j in range(i):
            y = B.pos[w, j]
            dx, dy, dz = x[0] - y[0], x[1] - y[1], x[2] - y[2]
            if dx * dx + dy * dy > (2.0 * D.reach) ** 2 or abs(dz) > 1.2:
                continue
            both = tran + W.inv_m[j]
            c = sh.box_box(centre[j], W.R[j], D.half, centre[i], R, D.half, W.pts, 0, W.box)
            if c:
                k = _log(L, A, D.contact, k, j, i, n, y, x, BOX, BOX, 0, P_BOX, both, c, olds)
            if B.arm_on[w, j]:
                c = sh.capsule_box(
                    arm[j], axis[j], D.arm_half, D.arm_r, centre[i], R, D.half, W.pts, 0
                )
                if c:
                    k = _log(
                        L, A, D.contact, k, j, i, n, y, x, ARM, BOX, 0, _arm(B, w, j), both, c, olds
                    )
            if B.arm_on[w, i]:
                c = sh.capsule_box(arm[i], axis[i], D.arm_half, D.arm_r, centre[j], W.R[j], D.half,
                                   W.pts, 0)  # fmt: skip
                if c:
                    k = _log(
                        L, A, D.contact, k, i, j, n, x, y, ARM, BOX, 0, _arm(B, w, i), both, c, olds
                    )
                if B.arm_on[w, j]:
                    c = sh.capsule_capsule(arm[j], axis[j], arm[i], axis[i], D.arm_half, D.arm_r,
                                           W.pts, 0)  # fmt: skip
                    kind = P_TWO_ARMS if B.ours[w, i] != B.ours[w, j] else _arm(B, w, i)
                    if c:
                        k = _log(
                            L, A, D.contact, k, j, i, n, y, x, ARM, ARM, 0, kind, both, c, olds
                        )
            if abs(dz) > 0.03 or R[8] < 0.995 or W.R[j, 8] < 0.995:
                for p, r in ((i, j), (j, i)):
                    for m in range(4):
                        px, py, pz = sh.to_world(
                            W.R[p], D.wheel_z[1] * (1 if m < 2 else -1),
                            D.wheel_z[1] * (1 if m % 2 == 0 else -1), D.wheel_z[0],
                        )  # fmt: skip
                        v = B.pos[w, p]
                        c = sh.sphere_box(v[0] + px, v[1] + py, v[2] + pz, D.wheel_r, centre[r],
                                          W.R[r], D.half, W.pts, 0)  # fmt: skip
                        if c:
                            k = _log(
                                L,
                                A,
                                D.contact,
                                k,
                                p,
                                r,
                                n,
                                v,
                                B.pos[w, r],
                                WHEEL + m,
                                BOX,
                                0,
                                P_WHEEL_BOX,
                                both,
                                c,
                                olds,
                            )
    return k


@njit
def _pull(B, F, D, W, w, n, i):
    """Speed the roller and the side plates of our intake give the balls at its mouth in a step."""
    E = D.grip
    R, x, c, a = W.R[i], B.pos[w, i], B.roller_at[w, i], B.roller_axis[w, i]
    ux, uy, uz = sh.to_local(R, B.vel[w, i, 0], B.vel[w, i, 1], B.vel[w, i, 2])
    p, q, r = B.spin[w, i]
    speed, drive = B.roller[w, i]
    load = 0.0
    back = W.outside[i]
    for k in range(W.mouth_n[i]):
        b = W.mouth[i, k]
        at, v, s = F.pos[w, b], F.vel[w, b], F.spin[w, b]
        lx, ly, lz = sh.to_local(R, at[0] - x[0], at[1] - x[1], at[2] - x[2])
        if not 0.3 < lx < MOUTH_X or abs(ly) >= E.half_width + 0.12:
            continue
        vx, vy, vz = sh.to_local(R, v[0], v[1], v[2])
        fx = fy = fz = tx = ty = tz = 0.0
        ox, oy, oz = lx - c[0], ly - c[1], lz - c[2]
        t = ph.clip(ox * a[0] + oy * a[1] + oz * a[2], -E.half_width, E.half_width)
        ox, oy, oz = ox - t * a[0], oy - t * a[1], oz - t * a[2]
        far = max(math.sqrt(ox * ox + oy * oy + oz * oz), 1e-9)
        deep = E.radius + BALL_R - far
        if deep > 0.0:
            nx, ny, nz = ox / far, oy / far, oz / far
            px, py, pz = lx - BALL_R * nx, ly - BALL_R * ny, lz - BALL_R * nz
            bx, by, bz = ux + q * pz - r * py, uy + r * px - p * pz, uz + p * py - q * px
            wx, wy, wz = a[1] * nz - a[2] * ny, a[2] * nx - a[0] * nz, a[0] * ny - a[1] * nx
            sx, sy, sz = sh.to_local(R, s[0], s[1], s[2])
            side = E.centring * ph.clip(-ly / E.band, -1.0, 1.0)
            gx = bx + speed * (wx + side * a[0]) - vx + BALL_R * (sy * nz - sz * ny)
            gy = by + speed * (wy + side * a[1]) - vy + BALL_R * (sz * nx - sx * nz)
            gz = bz + speed * (wz + side * a[2]) - vz + BALL_R * (sx * ny - sy * nx)
            closing = (vx - bx) * nx + (vy - by) * ny + (vz - bz) * nz
            press = max(E.stiffness * deep - E.damping * closing, 0.0)
            along = gx * nx + gy * ny + gz * nz
            gx, gy, gz = gx - along * nx, gy - along * ny, gz - along * nz
            rate = max(math.sqrt(gx * gx + gy * gy + gz * gz), 1e-9)
            f = min(E.friction * press, 0.5 * E.contact_m * rate / DT) / rate
            gx, gy, gz = f * gx, f * gy, f * gz
            fx, fy, fz = press * nx + gx, press * ny + gy, press * nz + gz
            tx, ty = -BALL_R * (ny * gz - nz * gy), -BALL_R * (nz * gx - nx * gz)
            tz = -BALL_R * (nx * gy - ny * gx)
            load += gx * wx + gy * wy + gz * wz
        if lz < c[2] + E.radius + BALL_R:
            for y in (-E.half_width, E.half_width):
                dx, dy = lx - ph.clip(lx, E.plate_x[0], E.plate_x[1]), ly - y
                far = max(math.hypot(dx, dy), 1e-9)
                deep = E.plate_r + BALL_R - far
                if deep > 0.0:
                    dx, dy = dx / far, dy / far
                    closing = (vx - ux) * dx + (vy - uy) * dy
                    press = max(E.plate_k * deep - E.damping * closing, 0.0)
                    fx += press * dx
                    fy += press * dy
        if abs(fx) + abs(fy) + abs(fz) == 0.0:
            continue
        out = W.outside[n + W.index[b]]
        gx, gy, gz = sh.to_world(R, fx, fy, fz)
        out[0], out[1], out[2] = out[0] + gx, out[1] + gy, out[2] + gz
        back[0], back[1], back[2] = back[0] - gx, back[1] - gy, back[2] - gz
        gx, gy, gz = sh.to_world(R, tx, ty, tz)
        out[3], out[4], out[5] = out[3] + gx, out[4] + gy, out[5] + gz
        back[3] -= ly * fz - lz * fy + tx
        back[4] -= lz * fx - lx * fz + ty
        back[5] -= lx * fy - ly * fx + tz
        W.busy[W.index[b]] = True
    want = drive * (E.surface if drive >= 0.0 else E.reverse)
    push = ph.clip(E.mass * (want - speed) / DT, -E.force, E.force)
    B.roller[w, i, 0] = speed + (push - load) * DT / E.mass


@njit
def _step(S, P, M, B, F, Q, D, W, w, n, todo, near_fixed, near_n, driven):
    im, ii = 1.0 / D.ball_m, 1.0 / D.ball_i
    U, pts = W.U, W.pts
    A = Rows(W.rows, W.bodies, U, W.R, W.inv_m, W.inv_i, W.pair, W.pair_of)
    ball = D.contact[P_BALL]
    centre = np.empty(3)
    for i in range(n):
        sh.matrix(B.quat[w, i], W.R[i])
        U[i, :3], U[i, 3:] = B.vel[w, i], B.spin[w, i]
        W.inv_m[i] = 1.0 / P.mass[w, i]
        W.inv_i[i, 0] = W.inv_i[i, 1] = 1.0 / (D.tilt_moi * P.mass[w, i])
        W.inv_i[i, 2] = 1.0 / P.moi[w, i]
    for q in range(todo):
        b = W.queue[q]
        U[n + q, :3], U[n + q, 3:] = F.vel[w, b], F.spin[w, b]
        W.inv_m[n + q] = im
        W.inv_i[n + q, :] = ii
        W.busy[q] = False
    pulled = False
    for i in range(n):
        if B.ours[w, i] and driven:
            if not pulled:
                W.outside[: n + todo] = 0.0
                pulled = True
            _pull(B, F, D, W, w, n, i)
    olds = W.counts[0]
    W.old[:olds], W.old_i[:olds] = W.log[:olds], W.log_i[:olds]
    W.counts[0] = 0
    k = _robots(B, D, Q, W, A, w, n, 0, olds, near_fixed, near_n)
    warm = np.empty(1)
    under = math.hypot(D.wheel_z[1], D.wheel_z[1]) + D.wheel_r + BALL_R + 0.02
    for i in range(n):
        R, x = W.R[i], B.pos[w, i]
        cx, cy, cz = sh.to_world(R, D.centre[0], D.centre[1], D.centre[2])
        centre[0], centre[1], centre[2] = x[0] + cx, x[1] + cy, x[2] + cz
        for m in range(W.push_n[i]):
            b = W.pushed[i, m]
            p, q = F.pos[w, b], W.index[b]
            if sh.sphere_box(p[0], p[1], p[2], BALL_R, centre, R, D.half, pts, 0):
                warm[0] = W.push_l[i, m]
                W.push_l[i, m] = -1.0 - k
                k = _contact(A, k, n + q, i, n, W.inv_m[i] + im, pts[0], p, x,
                             D.contact[P_BALL_BOX], warm)  # fmt: skip
                W.busy[q] = True
            else:
                W.push_l[i, m] = 0.0
            if math.hypot(p[0] - x[0], p[1] - x[1]) < under:
                for j in range(4):
                    px, py, pz = sh.to_world(
                        R,
                        D.wheel_z[1] * (1 if j < 2 else -1),
                        D.wheel_z[1] * (1 if j % 2 == 0 else -1),
                        D.wheel_z[0],
                    )
                    if sh.sphere_sphere(
                        x[0] + px, x[1] + py, x[2] + pz, D.wheel_r, p[0], p[1], p[2], BALL_R, pts, 0
                    ):
                        warm[0] = 0.0
                        k = _contact(A, k, i, n + q, n, W.inv_m[i] + im, pts[0], x, p,
                                     D.contact[P_WHEEL], warm)  # fmt: skip
                        W.busy[q] = True
    pairs = 0
    near, near_l, fixed, fixed_l, pos = W.near, W.near_l, W.fixed, W.fixed_l, F.pos
    for q in range(todo):
        b = W.queue[q]
        px, py, pz = pos[w, b, 0], pos[w, b, 1], pos[w, b, 2]
        for m in range(W.near_n[b]):
            o = near[b, m]
            dx, dy, dz = pos[w, o, 0] - px, pos[w, o, 1] - py, pos[w, o, 2] - pz
            far = dx * dx + dy * dy + dz * dz
            if far < 4.0 * BALL_R * BALL_R:
                far = max(math.sqrt(far), 1e-12)
                r = W.index[o]
                at = pairs
                pairs = _pair(
                    A,
                    pairs,
                    n + q,
                    n + r if r >= 0 else -1,
                    2.0 * im,
                    dx / far,
                    dy / far,
                    dz / far,
                    far - 2.0 * BALL_R,
                    0.5 * far,
                    0.5 * far,
                    im,
                    ii,
                    ball,
                    near_l[b, m],
                )
                near_l[b, m, 0] = -1.0 - at
                W.busy[q] = True
                if r >= 0:
                    W.busy[r] = True
            else:
                near_l[b, m, 0] = near_l[b, m, 1] = near_l[b, m, 2] = near_l[b, m, 3] = 0.0
        c = _cell(Q, px, py)
        for in_cell in range(Q.first[c], Q.first[c + 1]):
            o = Q.boxes[in_cell]
            if (pz < Q.high[o, 2] + BALL_R and pz > Q.low[o, 2] - BALL_R and px < Q.high[o, 0] + BALL_R
                    and px > Q.low[o, 0] - BALL_R and py < Q.high[o, 1] + BALL_R
                    and py > Q.low[o, 1] - BALL_R
                    and sh.sphere_box(px, py, pz, BALL_R, Q.pos[o], Q.rot[o], Q.half[o], pts,
                                      0)):  # fmt: skip
                slot = -1
                for j in range(3):
                    if fixed[b, j] == o or (fixed[b, j] < 0 and slot < 0):
                        slot = j
                        if fixed[b, j] == o:
                            break
                if slot >= 0:
                    if fixed[b, slot] != o:
                        fixed[b, slot] = o
                        fixed_l[b, slot, :] = 0.0
                    at = pairs
                    nx, ny, nz, gap = pts[0, 3], pts[0, 4], pts[0, 5], pts[0, 6]
                    pairs = _pair(A, pairs, n + q, -1, im, nx, ny, nz, gap, BALL_R + 0.5 * gap, 0.0,
                                  im, ii, ball, fixed_l[b, slot])  # fmt: skip
                    fixed_l[b, slot, 0] = -1.0 - at
                    W.busy[q] = True
    s = ball
    mu = s[5]
    damp, spring_k = 2.0 / (s[3] * s[0]), 1.0 / (s[3] * s[0] * s[1]) ** 2
    slow = DT * D.ball_damping * im
    fall = G * DT
    for q in range(todo):
        u = U[n + q]
        b = W.queue[q]
        gap = pos[w, b, 2] - BALL_R
        arm = BALL_R + 0.5 * gap
        if gap < 0.0 and W.busy[q]:
            at = pairs
            pairs = _pair(
                A, pairs, -1, n + q, im, 0.0, 0.0, 1.0, gap, 0.0, arm, im, ii, ball, W.floor_l[b]
            )
            W.floor_l[b, 0] = -1.0 - at
            u[0] -= slow * u[0]
            u[1] -= slow * u[1]
            u[2] -= slow * u[2] + fall
            continue
        vx, vy, vz, wx, wy = u[0], u[1], u[2], u[3], u[4]
        u[0] -= slow * vx
        u[1] -= slow * vy
        u[2] -= slow * vz + fall
        if gap >= 0.0:
            continue
        imp = impedance(s, gap)
        soft = (1.0 - imp) / imp * im * 2.0 * mu * mu * (1.0 + mu * mu)
        up = vz - DT * (damp * vz + spring_k * imp * gap)
        keep = 1.0 - DT * damp
        across = 1.0 / D.ball_m + arm * arm * ii
        press = 2.0 * (up - u[2]) / (soft + 4.0 * im)
        gx, gy = u[0] - arm * wy, u[1] + arm * wx
        turn = 2.0 * mu / (soft + 2.0 * mu * mu * across)
        dx, dy = turn * (keep * (vx - arm * wy) - gx), turn * (keep * (vy + arm * wx) - gy)
        if press <= 0.0 or abs(dx) > press or abs(dy) > press:
            keep_u = (u[0], u[1], u[2])
            u[0], u[1], u[2] = vx, vy, vz
            at = pairs
            pairs = _pair(
                A, pairs, -1, n + q, im, 0.0, 0.0, 1.0, gap, 0.0, arm, im, ii, ball, W.floor_l[b]
            )
            W.floor_l[b, 0] = -1.0 - at
            u[0], u[1], u[2] = keep_u
            continue
        u[0] += im * mu * dx
        u[1] += im * mu * dy
        u[2] += im * 2.0 * press
        u[3] += ii * arm * mu * dy
        u[4] -= ii * arm * mu * dx
    if pulled:
        for q in range(todo):
            if W.busy[q]:
                u, f = U[n + q], W.outside[n + q]
                for a in range(3):
                    u[a] += DT * im * f[a]
                    u[3 + a] += DT * ii * f[3 + a]
    f = np.zeros(5)
    for i in range(n):
        if driven:
            _drive(S, P, M, B, D, w, i, f)
        u, R = U[i], W.R[i]
        tx, ty, tz = sh.to_local(R, f[2], f[3], f[4])
        sx, sy, sz = B.spin[w, i]
        ix, iz = D.tilt_moi * P.mass[w, i], P.moi[w, i]
        u[0] += DT * f[0] / P.mass[w, i]
        u[1] += DT * f[1] / P.mass[w, i]
        u[2] -= fall
        u[3] += DT * (tx - (iz - ix) * sy * sz) / ix
        u[4] += DT * (ty - (ix - iz) * sx * sz) / ix
        u[5] += DT * tz / iz
        if pulled and B.ours[w, i]:
            g = W.outside[i]
            for a in range(3):
                u[a] += DT * g[a] / P.mass[w, i]
                u[3 + a] += DT * g[3 + a] * W.inv_i[i, a]
    if k + pairs:
        solve(W, k, n + todo, pairs)
    W.counts[2] += k + 4 * pairs
    for i in range(n):
        for m in range(W.push_n[i]):
            if W.push_l[i, m] < 0.0:
                W.push_l[i, m] = W.rows[int(-W.push_l[i, m]) - 1, 12]
    if pairs:
        for q in range(todo):
            b = W.queue[q]
            for m in range(W.near_n[b]):
                _keep(W.pair, near_l[b, m])
            for m in range(3):
                if fixed[b, m] >= 0:
                    _keep(W.pair, fixed_l[b, m])
            _keep(W.pair, W.floor_l[b])
    _finish(P, B, F, D, W, w, n, todo, Q)


@njit
def _keep(C, old):
    """Impulses of a contact for the next step to start from. -1 - m stands for contact m."""
    if old[0] < 0.0:
        m = int(-old[0]) - 1
        if m < C.shape[0]:
            old[0], old[1], old[2], old[3] = C[m, 19], C[m, 20], C[m, 21], C[m, 22]
        else:
            old[0] = old[1] = old[2] = old[3] = 0.0


@njit
def _finish(P, B, F, D, W, w, n, todo, Q):
    """Keep the forces for the next step's traction, then move everything."""
    for i in range(n):
        B.wheel_n[w, i, :] = 0.0
        B.wheel_l[w, i, :] = 0.0
        B.frame_n[w, i] = B.frame_drag[w, i] = B.total[w, i] = 0.0
        B.drag_at[w, i, :] = 0.0
        B.touched[w, i] = False
    for c in range(W.counts[0]):
        g = W.log_i[c]
        f = W.rows[g[5], 12]
        W.log[c, 7] = f
        up = abs(W.log[c, 5])
        load = up * f / DT
        for side in range(2):
            i, shape = g[side], g[2 + side]
            if i < 0:
                continue
            if shape >= WHEEL:
                B.wheel_n[w, i, shape - WHEEL] += load
                if g[4] == FLOOR:
                    B.wheel_l[w, i, shape - WHEEL] = f
            if up >= 0.5:
                B.total[w, i] += load
                B.touched[w, i] = True
                if shape == BOX:
                    B.frame_n[w, i] += load
                    on_bump = g[4] < FLOOR and g[1 - side] < 0 and Q.kind[g[4]] == BUMP
                    drag = load * (D.bump_mu if on_bump else D.tipped)
                    B.frame_drag[w, i] += drag
                    if D.drag_at_contact:
                        for a in range(3):
                            B.drag_at[w, i, a] += drag * (W.log[c, a] - B.pos[w, i, a])
    for i in range(n):
        for a in range(3):
            B.drag_at[w, i, a] /= max(B.frame_drag[w, i], 1e-12)
        B.seen[w, i] = W.R[i]
        B.seen_z[w, i] = B.pos[w, i]
        u, q = W.U[i], B.quat[w, i]
        for a in range(3):
            B.vel[w, i, a], B.spin[w, i, a] = u[a], u[3 + a]
            B.pos[w, i, a] += DT * u[a]
        t = math.sqrt(u[3] * u[3] + u[4] * u[4] + u[5] * u[5])
        half = 0.5 * DT * t
        c, s = math.cos(half), (math.sin(half) / t if t > 1e-12 else 0.5 * DT)
        x, y, z = s * u[3], s * u[4], s * u[5]
        a, b, d, e = q[0], q[1], q[2], q[3]
        q[0] = a * c - b * x - d * y - e * z
        q[1] = a * x + b * c + d * z - e * y
        q[2] = a * y - b * z + d * c + e * x
        q[3] = a * z + b * y - d * x + e * c
        t = 1.0 / math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        for a in range(4):
            q[a] *= t
    damped = 1.0 / (1.0 + DT * D.ball_damping / D.ball_m)
    for k in range(todo):
        b, u = W.queue[k], W.U[n + k]
        for a in range(3):
            v = F.vel[w, b, a]
            v += (u[a] - v) * damped
            F.vel[w, b, a], F.spin[w, b, a] = v, u[3 + a]
            F.pos[w, b, a] += DT * v


@njit
def _rest(F, W, w, n, todo):
    """Count the ticks a ball has lain still. One that leans on a robot does not sleep. One that
    only turns on the spot does, and keeps its spin: nothing in MuJoCo's model slows that down."""
    for k in range(todo):
        W.busy[k] = False
    for i in range(n):
        for m in range(W.push_n[i]):
            W.busy[W.index[W.pushed[i, m]]] |= W.push_l[i, m] > 0.0
    for k in range(todo):
        b = W.queue[k]
        v, s = F.vel[w, b], F.spin[w, b]
        fast = max(abs(v[0]), abs(v[1]), abs(v[2]), BALL_R * max(abs(s[0]), abs(s[1])))
        if fast < STILL_V and not W.busy[k]:
            F.still[w, b] = min(F.still[w, b] + 1, STILL_TICKS)
            if F.still[w, b] == STILL_TICKS:
                F.vel[w, b, :], F.spin[w, b, :2] = 0.0, 0.0
        else:
            F.still[w, b] = 0


@njit
def plan(S, B, w, i):
    """The robot's pose and speed as seen from above."""
    q = B.quat[w, i]
    S.pose[w, i, 0], S.pose[w, i, 1] = B.pos[w, i, 0], B.pos[w, i, 1]
    S.pose[w, i, 2] = math.atan2(
        2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3])
    )
    S.vel[w, i, 0], S.vel[w, i, 1] = B.vel[w, i, 0], B.vel[w, i, 1]
    S.vel[w, i, 2] = B.spin[w, i, 2]


@njit
def _note_hits(B, W, w):
    """Add the impulses of one physics step on the arms to the tick's."""
    for c in range(W.counts[0]):
        g = W.log_i[c]
        if g[2] != ARM and g[3] != ARM:
            continue
        m, n = 0, B.hits_n[w]
        while m < n:
            h = B.hits_i[w, m]
            if (h[0] == g[0] and h[1] == g[1] and h[2] == g[2] and h[3] == g[3]
                    and h[4] == g[4]):  # fmt: skip
                break
            m += 1
        if m == MAX_HITS:
            continue
        if m < n:
            B.hits[w, m, 7] += W.log[c, 7]
            continue
        B.hits[w, m] = W.log[c]
        for a in range(5):
            B.hits_i[w, m, a] = g[a]
        B.hits_n[w] = n + 1


@njit
def _move(S, P, M, B, F, Q, D, W, w, steps, driven, old):
    n = S.n[w]
    near_fixed = np.empty((MAX_ROBOTS, NEAR), np.int64)
    near_n = np.zeros(MAX_ROBOTS, np.int64)
    for i in range(n):
        x = B.pos[w, i]
        for o in range(Q.pos.shape[0]):
            if (near_n[i] < NEAR and (Q.robot[o] or Q.arm[o])
                    and x[0] - 0.9 < Q.high[o, 0] and x[0] + 0.9 > Q.low[o, 0]
                    and x[1] - 0.9 < Q.high[o, 1] and x[1] + 0.9 > Q.low[o, 1]):  # fmt: skip
                near_fixed[i, near_n[i]] = o
                near_n[i] += 1
    todo = _gather(B, F, Q, D, W, w, n, 0.0 if driven else SHOT_OUT)
    W.counts[0] = 0
    for _ in range(steps):
        _step(S, P, M, B, F, Q, D, W, w, n, todo, near_fixed, near_n, driven)
        if not old:
            _note_hits(B, W, w)
    _rest(F, W, w, n, todo)
    for i in range(n):
        plan(S, B, w, i)
    W.counts[3] = todo
    return todo


@njit
def _report(B, Q, W, w, n, old):
    """What the robots touch at the end of the tick, and the contacts of their arms."""
    m = 0
    for i in range(n):
        B.touch[w, i] = 0
        B.pairs[w, i, :] = False
    for c in range(W.counts[0]):
        g = W.log_i[c]
        if g[4] == FLOOR or g[2] >= WHEEL or g[3] >= WHEEL:
            continue
        if g[0] >= 0 and g[1] >= 0:
            B.pairs[w, g[0], g[1]] = B.pairs[w, g[1], g[0]] = True
        for side in range(2):
            i = g[side]
            if i >= 0:
                bump = g[1 - side] < 0 and Q.kind[g[4]] == BUMP
                what = ON_ROBOT if g[1 - side] >= 0 else ON_BUMP if bump else ON_STRUCTURE
                B.touch[w, i] |= what | (BY_INTAKE if g[2 + side] == ARM else 0)
        if old and m < MAX_HITS and (g[2] == ARM or g[3] == ARM):
            B.hits[w, m] = W.log[c]
            for a in range(5):
                B.hits_i[w, m, a] = g[a]
            m += 1
    if old:
        B.hits_n[w] = m


@nb.njit(cache=True, nogil=True, error_model="numpy")
def tick_part(W, first, every, S, P, M, B, F, Q, D, cmd, held, which, ticks, driven,
              old):  # fmt: skip
    """`ticks` of 20 ms in every world `which`. `driven` False: everything drops into place and no
    motor runs, as `Sim.reset` does before a match."""
    for w in range(first, S.pose.shape[0], every):
        if not which[w]:
            continue
        n = S.n[w]
        for _ in range(ticks):
            for i in range(n):
                B.was_pos[w, i], B.was_quat[w, i] = B.pos[w, i], B.quat[w, i]
                B.was_vel[w, i], B.was_spin[w, i] = B.vel[w, i], B.spin[w, i]
                if driven:
                    _begin(S, P, M, B, D, Q, w, i, cmd[w, i], held[w, i])
            B.hits_n[w] = 0
            _move(S, P, M, B, F, Q, D, W, w, SUBSTEPS, driven, old)
        _report(B, Q, W, w, n, old)
