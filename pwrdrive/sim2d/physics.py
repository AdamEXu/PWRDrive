"""The planar physics behind `bumpers.BumperSim`: numba kernels, one world at a time.

The drivetrain is MuJoCo's (`pwrdrive.dynamics.swerve`, drive_law="torque") at its 4 ms step, not
a surrogate. Contact is MuJoCo's soft constraint solved in the plane: a contact exists while two
outlines overlap and is pushed apart by the same reference acceleration and impedance. The bump is
the one thing that has no geometry here: `_bump` applies forces whose size `fit_bump` measured.
"""

from __future__ import annotations

import math
from collections import namedtuple

import numpy as np

from pwrdrive.jit_cache import nb

njit = nb.njit(cache=True, error_model="numpy", fastmath=False)

DT = 0.004
SUBSTEPS = 5
QUEUE = 16  # ticks of command delay at most
G = 9.81
MAX_PARTS = 12
MAX_VERTS = 8
MAX_CONTACTS = 64
ITERATIONS = 12
SOLID, ROBOT, PART, BUMP = 1, 2, 4, 8  # bits of `touch`: a structure, a robot, with what
# overhangs the bumper, on a bump

State = namedtuple(
    "State",
    "pose vel az set_az set_v queue eff left held vbus brown recover touch hit seed kind n",
)
Plant = namedtuple(
    "Plant",
    "mass moi cof efficiency voc rpack steer_k offset latency amps overrun_p overrun_mean "
    "overrun_max friction",
)
Motor = namedtuple(
    "Motor",
    "arm steer_cap steer_dead kp kv resistance volts_per_mps newton_per_amp stator supply tau "
    "floor v_recover t_recover ceiling lateral max_vel max_omega",
)
# verts (K, P, V, 2), count (K, P), radius (K, P), soft (K, P), parts (K,), reach (K,), tall (K,)
Shapes = namedtuple("Shapes", "verts count radius soft parts reach tall")
# Convex solids: corners anticlockwise (O, MAX_VERTS, 2), outward normals of the faces that start
# there, corner counts. The first `plain` stop every robot, the rest only one too tall for a trench.
# bumps (Z, 4): cx cy, half length, half width; crossed along x. crest: half the flat top. lip: the
# ramp's height at its foot.
Field = namedtuple("Field", "solid_v solid_h solid_n plain bumps bump_height crest lip")
# What `fit_bump` fits. up, down: share of the weight's pull along the slope that is felt going up
# and coming down. strike, strike_2: speed lost by a wheel at the foot of the ramp, the second for
# a robot that already stands on it. crest: the same at the top edges. fly_v, fly_k: m/s above
# which the wheels leave the ground and how fast grip goes with it, from fly_from to fly_to +
# fly_far * speed (m past the middle). belly_at, belly_span, belly_lag: m, where the belly touches
# the top. drag, grip: what it costs there. twist: how much of all this turns the robot.
BUMP_KEYS = (
    "up", "down", "strike", "strike_2", "crest", "fly_v", "fly_k", "fly_from", "fly_to", "fly_far",
    "belly_at", "belly_span", "belly_lag", "drag", "grip", "twist",
)  # fmt: skip

# MuJoCo's contact parameters, `core/model.py`: solref time constant, then solimp dmin, dmax, width.
RIGID = (0.02, 0.9, 0.95, 0.001)
SOFT = (0.05, 0.6, 0.95, 0.03)  # the intake


def solids(outlines) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`Field`'s first three arrays from anticlockwise convex outlines."""
    v, h = np.zeros((len(outlines), MAX_VERTS, 2)), np.zeros((len(outlines), MAX_VERTS, 2))
    n = np.zeros(len(outlines), np.int64)
    for o, outline in enumerate(outlines):
        c = np.asarray(outline, float)
        if not 3 <= len(c) <= MAX_VERTS:
            raise ValueError(f"a solid needs 3 to {MAX_VERTS} corners, not {len(c)}")
        e = np.roll(c, -1, 0) - c
        n[o], v[o, : len(c)] = len(c), c
        h[o, : len(c)] = np.stack((e[:, 1], -e[:, 0]), -1) / np.linalg.norm(e, axis=1)[:, None]
    return v, h, n


def box(cx, cy, hx, hy) -> list[tuple[float, float]]:
    return [(cx + hx, cy - hy), (cx + hx, cy + hy), (cx - hx, cy + hy), (cx - hx, cy - hy)]


@njit
def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@njit
def clip(v, lo, hi):
    return min(max(v, lo), hi)


@njit
def uniform(seed, w):
    """splitmix64, one stream per world."""
    seed[w] += np.uint64(0x9E3779B97F4A7C15)
    z = seed[w]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return float(z >> np.uint64(11)) * (1.0 / 9007199254740992.0)


# --- the control tick -----------------------------------------------------------------


@njit
def drive_yaw(S, w, i):
    """Yaw at the start of a tick, as seen by the drivetrain.

    MuJoCo's xmat is from before the last 4 ms integration. Undo that step with the
    angular velocity that advanced the pose. After contact, keep the current yaw used
    by the planar contact and bump models for the first sample.
    """
    if S.touch[w, i]:
        return S.pose[w, i, 2]
    return S.pose[w, i, 2] - S.vel[w, i, 2] * DT


@njit
def _command(S, P, M, w, i, cmd, held, yaw):
    """Delay, loop overruns, then the module setpoints: what the robot does once in 20 ms."""
    if held >= 0:
        S.held[w, i] = held == 1
    else:
        u, v = uniform(S.seed, w), uniform(S.seed, w)
        if S.left[w, i] <= 0 and u < P.overrun_p[w]:
            q = 1.0 / max(P.overrun_mean[w], 1.0)
            k = 1 if q >= 1.0 else 1 + int(math.log(1.0 - v) / math.log(1.0 - q))
            S.left[w, i] = min(max(k, 1), P.overrun_max[w])
        S.held[w, i] = S.left[w, i] > 0
        S.left[w, i] = max(S.left[w, i] - (1 if S.held[w, i] else 0), 0)
    if S.held[w, i]:
        return
    d = P.latency[w, i]
    for a in range(3):
        top = M.max_omega if a == 2 else M.max_vel
        c = clip(cmd[a], -top, top)
        if d <= 0:
            S.eff[w, i, a] = c
        else:
            S.eff[w, i, a] = S.queue[w, i, 0, a]
            for k in range(d - 1):
                S.queue[w, i, k, a] = S.queue[w, i, k + 1, a]
            S.queue[w, i, d - 1, a] = c
    setpoints(S, M, w, i, yaw)


@njit
def setpoints(S, M, w, i, yaw):
    """What the swerve controller asks of each module for the command in `S.eff`."""
    c, s = math.cos(yaw), math.sin(yaw)
    ex, ey, ew = S.eff[w, i, 0], S.eff[w, i, 1], S.eff[w, i, 2]
    bx, by = c * ex + s * ey, -s * ex + c * ey
    for m in range(4):
        rx, ry = M.arm * (1 if m < 2 else -1), M.arm * (1 if m % 2 == 0 else -1)
        mx, my = bx - ew * ry, by + ew * rx
        speed, target = math.hypot(mx, my), math.atan2(my, mx)
        if abs(wrap(target - S.az[w, i, m])) > 0.5 * math.pi:
            target, speed = wrap(target + math.pi), -speed
        S.set_az[w, i, m], S.set_v[w, i, m] = target, speed


# --- the drivetrain -------------------------------------------------------------------


@njit
def _drive(S, P, M, w, i, yaw, grip, out):
    """World force and yaw torque of the four modules for one 4 ms step. `grip` (4,) is each
    wheel's friction limit in newtons."""
    c, s = math.cos(yaw), math.sin(yaw)
    vx, vy, om = S.vel[w, i, 0], S.vel[w, i, 1], S.vel[w, i, 2]
    bx, by = c * vx + s * vy, -s * vx + c * vy
    vb = S.vbus[w, i]
    p_lim = M.supply * vb
    fx = fy = tz = draw = 0.0
    for m in range(4):
        rx, ry = M.arm * (1 if m < 2 else -1), M.arm * (1 if m % 2 == 0 else -1)
        err = wrap(S.set_az[w, i, m] - S.az[w, i, m])
        if abs(err) >= M.steer_dead:
            step = err * (1.0 - math.exp(-P.steer_k[w, i, m] * DT))
            S.az[w, i, m] = wrap(S.az[w, i, m] + clip(step, -M.steer_cap * DT, M.steer_cap * DT))
        th = S.az[w, i, m] + P.offset[w, i, m]
        ca, sa = math.cos(th), math.sin(th)
        gx, gy = bx - om * ry, by + om * rx
        roll, side = gx * ca + gy * sa, gy * ca - gx * sa
        want = S.set_v[w, i, m]
        bemf = M.volts_per_mps * roll
        volts = clip(M.kv * want + M.kp * (want - roll), -vb, vb)
        amps = clip((volts - bemf) / M.resistance, -M.stator, M.stator)
        applied = bemf + amps * M.resistance
        if amps * applied > p_lim:
            sg = 1.0 if amps > 0.0 else -1.0
            b = bemf * sg
            amps = clip(
                sg * (-b + math.sqrt(b * b + 4.0 * M.resistance * p_lim)) * 0.5 / M.resistance,
                -M.stator, M.stator,
            )  # fmt: skip
            applied = bemf + amps * M.resistance
        if S.brown[w, i]:
            amps, applied = 0.0, bemf
        draw += amps * applied
        cap = grip[m]
        along = clip(P.efficiency[w, i, m] * M.newton_per_amp * amps, -cap, cap)
        rest = math.sqrt(max(cap * cap - along * along, 0.0))
        across = clip(-M.lateral * side, -rest, rest)
        px, py = along * ca - across * sa, along * sa + across * ca
        fx += px
        fy += py
        tz += rx * py - ry * px
    load = draw / max(vb, 1e-6) + (0.0 if S.brown[w, i] else P.amps[w, i])
    goal = clip(P.voc[w, i] - P.rpack[w, i] * load, 0.0, M.ceiling)
    S.vbus[w, i] += min(1.0, DT / M.tau) * (goal - vb)
    if S.vbus[w, i] < M.floor:
        S.brown[w, i] = True
    if S.vbus[w, i] >= M.v_recover:
        S.recover[w, i] += DT
        if S.recover[w, i] >= M.t_recover:
            S.brown[w, i] = False
    else:
        S.recover[w, i] = 0.0
    out[0], out[1], out[2] = c * fx - s * fy, s * fx + c * fy, tz


# --- the bump -------------------------------------------------------------------------


@njit
def _height(F, z, u):
    """Height of a bump at `u` m from its middle line."""
    hx = F.bumps[z, 2]
    if u >= hx:
        return 0.0
    return F.lip + (F.bump_height - F.lip) * min(1.0, (hx - u) / (hx - F.crest))


@njit
def _bump(S, P, M, F, B, w, i, grip, out):
    """What a bump does to a robot, wheel by wheel (see `BUMP_KEYS`). Adds a world force and a yaw
    torque to `out`, takes grip away and returns whether any wheel is on a bump."""
    x, y, yaw = S.pose[w, i]
    out[0] = out[1] = out[2] = 0.0
    z = -1
    for k in range(F.bumps.shape[0]):
        if (abs(x - F.bumps[k, 0]) < F.bumps[k, 2] + 0.5
                and abs(y - F.bumps[k, 1]) < F.bumps[k, 3] + 0.45):  # fmt: skip
            z = k
            break
    if z < 0:
        return False
    up, down, strike, strike_2, crest, fly_v, fly_k, fly_from = B[:8]
    fly_to, fly_far, belly_at, belly_span, belly_lag, drag, grip_loss, twist = B[8:]
    cx, cy, hx, hy = F.bumps[z]
    top = F.bump_height
    tan = (top - F.lip) / (hx - F.crest)
    c, s = math.cos(yaw), math.sin(yaw)
    quarter = 0.25 * P.mass[w, i]
    vx, vy, om = S.vel[w, i]
    on = False
    mean = 0.0
    for m in range(4):
        rx, ry = M.arm * (1 if m < 2 else -1), M.arm * (1 if m % 2 == 0 else -1)
        dx, dy = x + c * rx - s * ry - cx, y + s * rx + c * ry - cy
        if abs(dx) < hx and abs(dy) < hy:
            on = True
            mean += 0.25 * _height(F, z, abs(dx))
    if not on:
        return False
    along = math.copysign(1.0, vx)
    past = (x - cx) * along
    speed = abs(vx)
    hold = 1.0
    if fly_from < past < fly_to + fly_far * speed:
        hold = clip(1.0 - fly_k * (speed - fly_v), 0.0, 1.0)
        for m in range(4):
            grip[m] *= hold
    for m in range(4):
        rx, ry = M.arm * (1 if m < 2 else -1), M.arm * (1 if m % 2 == 0 else -1)
        qx, qy = c * rx - s * ry, s * rx + c * ry
        dx, dy = x + qx - cx, y + qy - cy
        if abs(dy) >= hy:
            continue
        v = vx - om * qy
        u, after = abs(dx), abs(dx + v * DT)
        f = 0.0
        if F.crest <= u < hx:
            slope = -tan if dx > 0.0 else tan
            f -= hold * (up if slope * v >= 0.0 else down) * quarter * G * slope
        lost = 0.0
        if after < hx <= u:
            lost = strike + strike_2 * mean / top
        elif (after - F.crest) * (u - F.crest) <= 0.0:
            lost = crest
        f -= min(lost, 1.0) * quarter * v / DT
        out[0] += f
        out[2] -= twist * qy * f
    # The wheels' plane over the top edge, and how far the belly is into it.
    xb = x - belly_lag * along
    under = slope_x = 0.0
    for m in range(4):
        rx, ry = M.arm * (1 if m < 2 else -1), M.arm * (1 if m % 2 == 0 else -1)
        qx = c * rx - s * ry
        h = _height(F, z, abs(xb + qx - cx))
        under += 0.25 * h
        slope_x += h * qx / (4.0 * M.arm * M.arm)
    if abs(xb - cx) < 0.6 and abs(y - cy) < hy:
        share = clip((top - under - slope_x * (cx - xb) - belly_at) / belly_span, 0.0, 1.0)
        if share > 0.0:
            for m in range(4):
                grip[m] *= 1.0 - grip_loss * share
            v = math.hypot(vx, vy)
            f = min(drag * share * G, v / DT) * P.mass[w, i] / max(v, 1e-6)
            out[0] -= f * vx
            out[1] -= f * vy
            t = drag * share * G * P.mass[w, i] * 1.4142 * M.arm
            out[2] -= math.copysign(min(t, P.moi[w, i] * abs(om) / DT), om)
    return True


# --- outlines -------------------------------------------------------------------------


@njit
def _place(Sh, k, p, x, y, c, s, V, N):
    """World vertices and outward normals of one part. A two-point part is a rounded bar."""
    n = Sh.count[k, p]
    for q in range(n):
        a, b = Sh.verts[k, p, q]
        V[q, 0], V[q, 1] = x + c * a - s * b, y + s * a + c * b
    for q in range(n):
        r = (q + 1) % n
        ex, ey = V[r, 0] - V[q, 0], V[r, 1] - V[q, 1]
        d = max(math.hypot(ex, ey), 1e-12)
        N[q, 0], N[q, 1] = ey / d, -ex / d
    return n


@njit
def _face(Va, Na, na, Vb, nb_):
    best, at = -1e18, 0
    for f in range(na):
        low = 1e18
        for q in range(nb_):
            low = min(low, (Vb[q, 0] - Va[f, 0]) * Na[f, 0] + (Vb[q, 1] - Va[f, 1]) * Na[f, 1])
        if low > best:
            best, at = low, f
    return best, at


@njit
def _nearest(Va, na, Vb, nb_):
    """Closest points of two outlines that are apart: (distance, on a, on b)."""
    best = 1e18
    ax = ay = bx = by = 0.0
    for swap in (False, True):
        U, nu, W, nw = (Vb, nb_, Va, na) if swap else (Va, na, Vb, nb_)
        for q in range(nu):
            px, py = U[q]
            for f in range(nw):
                g = (f + 1) % nw
                ex, ey = W[g, 0] - W[f, 0], W[g, 1] - W[f, 1]
                t = ((px - W[f, 0]) * ex + (py - W[f, 1]) * ey) / max(ex * ex + ey * ey, 1e-18)
                t = clip(t, 0.0, 1.0)
                cx, cy = W[f, 0] + t * ex, W[f, 1] + t * ey
                d = math.hypot(px - cx, py - cy)
                if d < best:
                    best = d
                    if swap:
                        ax, ay, bx, by = cx, cy, px, py
                    else:
                        ax, ay, bx, by = px, py, cx, cy
    return best, ax, ay, bx, by


@njit
def _add(C, count, a, b, nx, ny, px, py, dist, soft, many, margin):
    """One contact: normal from a to b, `dist` negative where they overlap. One within `margin`
    is noted but pushes nothing."""
    if dist >= margin or count >= MAX_CONTACTS:
        return count
    c = C[count]
    c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8] = a, b, nx, ny, px, py, dist, soft, many
    c[9] = c[10] = 0.0
    return count + 1


@njit
def _collide(Va, Na, na, ra, Vb, Nb, nb_, rb, a, b, soft, margin, C, count):
    """Up to two contacts between two outlines, each grown by its radius."""
    r = ra + rb
    sa, fa = _face(Va, Na, na, Vb, nb_)
    if sa > r + margin:
        return count
    sb, fb = _face(Vb, Nb, nb_, Va, na)
    if sb > r + margin:
        return count
    many = 1.0 if r > 0.0 else 2.0  # MuJoCo puts a point at the top and one at the bottom
    if max(sa, sb) > 0.0:
        d, ax, ay, bx, by = _nearest(Va, na, Vb, nb_)
        if d > r + margin:
            return count
        if d > max(sa, sb) + 1e-5 and d > 1e-9:  # corner to corner
            nx, ny = (bx - ax) / d, (by - ay) / d
            return _add(C, count, a, b, nx, ny, 0.5 * (ax + bx), 0.5 * (ay + by), d - r, soft, many,
                        margin)  # fmt: skip
    if sa >= sb - 1e-6:
        VR, NR, nr, f, VI, NI, ni, rr, sign = Va, Na, na, fa, Vb, Nb, nb_, ra, 1.0
    else:
        VR, NR, nr, f, VI, NI, ni, rr, sign = Vb, Nb, nb_, fb, Va, Na, na, rb, -1.0
    nx, ny = NR[f]
    low, inc = 1e18, 0
    for q in range(ni):
        d = NI[q, 0] * nx + NI[q, 1] * ny
        if d < low:
            low, inc = d, q
    g, h = (f + 1) % nr, (inc + 1) % ni
    tx, ty = -ny, nx
    lo, hi = tx * VR[f, 0] + ty * VR[f, 1], tx * VR[g, 0] + ty * VR[g, 1]
    x0, y0, x1, y1 = VI[inc, 0], VI[inc, 1], VI[h, 0], VI[h, 1]
    s0, s1 = tx * x0 + ty * y0, tx * x1 + ty * y1
    t0, t1 = 0.0, 1.0
    if abs(s1 - s0) > 1e-12:
        u, v = (lo - s0) / (s1 - s0), (hi - s0) / (s1 - s0)
        t0, t1 = max(t0, min(u, v)), min(t1, max(u, v))
    if t0 > t1:
        t0 = t1 = clip(0.5 * (t0 + t1), 0.0, 1.0)
    for t in (t0, t1):
        x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
        apart = (x - VR[f, 0]) * nx + (y - VR[f, 1]) * ny
        back = 0.5 * (apart - rr + (r - rr))
        count = _add(C, count, a, b, sign * nx, sign * ny, x - back * nx, y - back * ny,
                     apart - r, soft, many, margin)  # fmt: skip
        if t1 - t0 < 1e-9:
            break
    return count


@njit
def _overlap(C, first, count):
    for k in range(first, count):  # noqa: SIM110  numba has no any()
        if C[k, 6] < 0.0:
            return True
    return False


@njit
def _find(S, Sh, F, w, margin, near_box, near_bot, C, work):
    """Every contact of one world. `near_*` are this tick's broad phase."""
    V, N = work
    count = 0
    n = S.n[w]
    for i in range(n):
        k = S.kind[w, i]
        x, y, yaw = S.pose[w, i]
        c, s = math.cos(yaw), math.sin(yaw)
        placed = False
        for o in range(near_box.shape[1]):
            if not near_box[i, o]:
                continue
            if not placed:
                for p in range(Sh.parts[k]):
                    _place(Sh, k, p, x, y, c, s, V[0, p], N[0, p])
                placed = True
            for p in range(Sh.parts[k]):
                before = count
                count = _collide(F.solid_v[o], F.solid_h[o], F.solid_n[o], 0.0, V[0, p], N[0, p],
                                 Sh.count[k, p], Sh.radius[k, p], -1 - o, i, Sh.soft[k, p], margin,
                                 C, count)  # fmt: skip
                if _overlap(C, before, count):
                    S.touch[w, i] |= SOLID | (PART if Sh.soft[k, p] else 0)
        for j in range(i):
            if not near_bot[i, j]:
                continue
            if not placed:
                for p in range(Sh.parts[k]):
                    _place(Sh, k, p, x, y, c, s, V[0, p], N[0, p])
                placed = True
            kj = S.kind[w, j]
            xj, yj, tj = S.pose[w, j]
            cj, sj = math.cos(tj), math.sin(tj)
            for q in range(Sh.parts[kj]):
                _place(Sh, kj, q, xj, yj, cj, sj, V[1, q], N[1, q])
            for q in range(Sh.parts[kj]):
                for p in range(Sh.parts[k]):
                    before = count
                    soft = max(Sh.soft[k, p], Sh.soft[kj, q])
                    count = _collide(V[1, q], N[1, q], Sh.count[kj, q], Sh.radius[kj, q],
                                     V[0, p], N[0, p], Sh.count[k, p], Sh.radius[k, p],
                                     j, i, soft, margin, C, count)  # fmt: skip
                    if _overlap(C, before, count):
                        S.touch[w, i] |= ROBOT | (PART if Sh.soft[k, p] else 0)
                        S.touch[w, j] |= ROBOT | (PART if Sh.soft[kj, q] else 0)
    return count


@njit
def _aim(S, P, w, C, count):
    """What each contact asks for, from the velocities before the drive forces: MuJoCo's reference
    acceleration as a velocity after this step, and how far a force may fall short of it."""
    for k in range(count):
        c = C[k]
        a, b, nx, ny, px, py = int(c[0]), int(c[1]), c[2], c[3], c[4], c[5]
        rbx, rby = px - S.pose[w, b, 0], py - S.pose[w, b, 1]
        ux, uy = S.vel[w, b, 0] - S.vel[w, b, 2] * rby, S.vel[w, b, 1] + S.vel[w, b, 2] * rbx
        inv = 1.0 / P.mass[w, b]
        if a >= 0:
            rax, ray = px - S.pose[w, a, 0], py - S.pose[w, a, 1]
            ux -= S.vel[w, a, 0] - S.vel[w, a, 2] * ray
            uy -= S.vel[w, a, 1] + S.vel[w, a, 2] * rax
            inv += 1.0 / P.mass[w, a]
        closing = -(ux * nx + uy * ny)
        c[13] = closing if c[6] < 0.0 else 0.0
        bx = S.vel[w, b, 0] - S.vel[w, b, 2] * rby
        by = S.vel[w, b, 1] + S.vel[w, b, 2] * rbx
        c[15] = max(-(bx * nx + by * ny), 0.0)
        c[14] = max((bx - ux) * nx + (by - uy) * ny, 0.0)
        c[16] = c[17] = 0.0
        if a >= 0:
            dx, dy = S.pose[w, b, 0] - S.pose[w, a, 0], S.pose[w, b, 1] - S.pose[w, a, 1]
            d = max(math.hypot(dx, dy), 1e-9)
            c[16] = (S.vel[w, a, 0] * dx + S.vel[w, a, 1] * dy) / d
            c[17] = -(S.vel[w, b, 0] * dx + S.vel[w, b, 1] * dy) / d
        if c[6] >= 0.0:
            continue
        S.hit[w, b] = max(S.hit[w, b], closing)
        if a >= 0:
            S.hit[w, a] = max(S.hit[w, a], closing)
        tc, d0, d1, width = SOFT if c[7] > 0.0 else RIGID
        z = min(-c[6] / width, 1.0)
        imp = d0 + (d1 - d0) * (2.0 * z * z if z < 0.5 else 1.0 - 2.0 * (1.0 - z) ** 2)
        stiff, damp = 1.0 / (d1 * d1 * tc * tc), 2.0 / (d1 * tc)
        c[11] = (1.0 - imp) / imp * inv / c[8]
        c[12] = damp * closing * DT - stiff * imp * c[6] * DT - closing


@njit
def _push(S, P, w, C, count, mu):
    """Gauss-Seidel over the contacts: every force f >= 0 obeys J a + R f = a_ref."""
    for _ in range(ITERATIONS):
        moved = 0.0
        for k in range(count):
            c = C[k]
            if c[6] >= 0.0:
                continue
            a, b, nx, ny, px, py = int(c[0]), int(c[1]), c[2], c[3], c[4], c[5]
            ib, jb = 1.0 / P.mass[w, b], 1.0 / P.moi[w, b]
            rbx, rby = px - S.pose[w, b, 0], py - S.pose[w, b, 1]
            ia = ja = rax = ray = 0.0
            if a >= 0:
                ia, ja = 1.0 / P.mass[w, a], 1.0 / P.moi[w, a]
                rax, ray = px - S.pose[w, a, 0], py - S.pose[w, a, 1]
            for tangent in range(2 if mu > 0.0 else 1):
                dx, dy = (-ny, nx) if tangent else (nx, ny)
                ux, uy = S.vel[w, b, 0] - S.vel[w, b, 2] * rby, S.vel[w, b, 1] + S.vel[w, b, 2] * rbx
                if a >= 0:
                    ux -= S.vel[w, a, 0] - S.vel[w, a, 2] * ray
                    uy -= S.vel[w, a, 1] + S.vel[w, a, 2] * rax
                ca, cb = rax * dy - ray * dx, rbx * dy - rby * dx
                eff = ia + ib + ca * ca * ja + cb * cb * jb
                speed = ux * dx + uy * dy
                if tangent:
                    new = clip(c[10] - speed / eff, -mu * c[9], mu * c[9])
                    j, c[10] = new - c[10], new
                else:
                    new = max(c[9] + (c[12] - speed - c[11] * c[9]) / (eff + c[11]), 0.0)
                    j, c[9] = new - c[9], new
                moved = max(moved, abs(j) * eff)
                S.vel[w, b, 0] += j * dx * ib
                S.vel[w, b, 1] += j * dy * ib
                S.vel[w, b, 2] += j * cb * jb
                if a >= 0:
                    S.vel[w, a, 0] -= j * dx * ia
                    S.vel[w, a, 1] -= j * dy * ia
                    S.vel[w, a, 2] -= j * ca * ja
        if moved < 1e-5:
            break


@njit
def _broad(S, Sh, F, w, near_box, near_bot):
    """Who can touch what within this tick, 0.25 m being further than two robots close in one."""
    any_ = False
    n = S.n[w]
    for i in range(n):
        x, y = S.pose[w, i, 0], S.pose[w, i, 1]
        k = S.kind[w, i]
        r = Sh.reach[k] + 0.15
        for o in range(near_box.shape[1]):
            hit = o < F.plain or Sh.tall[k]
            for f in range(F.solid_n[o]):
                if not hit:
                    break
                v, h = F.solid_v[o, f], F.solid_h[o, f]
                hit = (x - v[0]) * h[0] + (y - v[1]) * h[1] < r
            near_box[i, o] = hit
            any_ |= hit
        for j in range(i):
            d = Sh.reach[k] + Sh.reach[S.kind[w, j]] + 0.25
            hit = (x - S.pose[w, j, 0]) ** 2 + (y - S.pose[w, j, 1]) ** 2 < d * d
            near_bot[i, j] = hit
            any_ |= hit
    return any_


# --- one tick -------------------------------------------------------------------------


LOG = 14  # numbers per row of a tick's log: a, b, point, normal, gap, closing speed, what a and b
# brought to it, their speeds toward each other's centre, impulse, 1 once it has pushed


@njit
def _note(C, count, L, logged):
    """Fold a step's contacts into the tick's log: one row per pair, at its fastest closing."""
    for k in range(count):
        c = C[k]
        row = -1
        for q in range(logged):
            if L[q, 0] == c[0] and L[q, 1] == c[1]:
                row = q
                break
        if row < 0:
            if logged >= L.shape[0]:
                continue
            row, logged = logged, logged + 1
            L[row] = 0.0
            L[row, 6], L[row, 7] = 1e9, -1e9
        o = L[row]
        touching = c[6] < 0.0
        if c[13] > o[7] or (touching and o[13] == 0.0):
            o[0], o[1], o[2], o[3], o[4], o[5] = c[0], c[1], c[4], c[5], c[2], c[3]
            o[7], o[8], o[9], o[10], o[11] = c[13], c[14], c[15], c[16], c[17]
        o[6] = min(o[6], c[6])
        if touching:
            o[12] += c[9]
            o[13] = 1.0
    return logged


@njit
def substeps(S, P, M, Sh, F, B, w, crosses, margin, L):
    """One tick under the setpoints already given. `crosses` (n,): who feels the bumps. Contacts
    nearer than `margin` go into `L` (rows, LOG); returns how many rows that took."""
    n = S.n[w]
    logged = 0
    grip, f, g = np.empty(4), np.empty(3), np.empty(3)
    seen = np.empty(n)
    for i in range(n):
        seen[i] = drive_yaw(S, w, i)
        S.touch[w, i], S.hit[w, i] = 0, 0.0
    near_box = np.empty((n, F.solid_n.shape[0]), nb.boolean)
    near_bot = np.empty((n, n), nb.boolean)
    C = np.empty((MAX_CONTACTS, 18))
    work = (np.empty((2, MAX_PARTS, MAX_VERTS, 2)), np.empty((2, MAX_PARTS, MAX_VERTS, 2)))
    close = _broad(S, Sh, F, w, near_box, near_bot)
    for _ in range(SUBSTEPS):
        count = _find(S, Sh, F, w, margin, near_box, near_bot, C, work) if close else 0
        if count:
            _aim(S, P, w, C, count)
        for i in range(n):
            grip[:] = 0.25 * P.cof[w, i] * P.mass[w, i] * G
            on = crosses[i] and _bump(S, P, M, F, B, w, i, grip, g)
            if on:
                S.touch[w, i] |= BUMP
            # From first contact to the end of this tick, use the same pose as the
            # contact solver and the fitted bump forces.
            yaw = S.pose[w, i, 2] if S.touch[w, i] else seen[i]
            _drive(S, P, M, w, i, yaw, grip, f)
            seen[i] = S.pose[w, i, 2]
            if on:
                f += g
            S.vel[w, i, 0] += f[0] / P.mass[w, i] * DT
            S.vel[w, i, 1] += f[1] / P.mass[w, i] * DT
            S.vel[w, i, 2] += f[2] / P.moi[w, i] * DT
        if count:
            _push(S, P, w, C, count, P.friction[w])
            if L.shape[0]:
                logged = _note(C, count, L, logged)
        for i in range(n):
            S.pose[w, i, 0] += S.vel[w, i, 0] * DT
            S.pose[w, i, 1] += S.vel[w, i, 1] * DT
            S.pose[w, i, 2] = wrap(S.pose[w, i, 2] + S.vel[w, i, 2] * DT)
    return logged


@njit
def tick(S, P, M, Sh, F, B, w, cmd, held):
    n = S.n[w]
    for i in range(n):
        _command(S, P, M, w, i, cmd[i], held[i], drive_yaw(S, w, i))
    substeps(S, P, M, Sh, F, B, w, np.ones(n, nb.boolean), 0.0, np.empty((0, LOG)))


@nb.njit(cache=True, parallel=True, error_model="numpy")
def tick_all(S, P, M, Sh, F, B, cmd, held):
    for w in nb.prange(S.pose.shape[0]):
        tick(S, P, M, Sh, F, B, w, cmd[w], held[w])
