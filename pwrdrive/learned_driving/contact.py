"""Bumper contact between square robots and against fixed structures.

Robots are rigid squares with mass and yaw inertia. Contacts are found up to one tick ahead and
resolved as inelastic impulses with Coulomb friction between the bumpers, so nothing sinks in
and nothing bounces. How hard a robot can push, or resist being pushed, is not decided here: it
is whatever its drivetrain can put down before its wheels slip or its motors run out, which
`kernel.body_accel` has already applied to the velocities this solver receives.
"""

from __future__ import annotations

import math

import numpy as np

from .geometry import njit

MAX_CONTACTS = 96
LOOKAHEAD = 0.20  # m; two robots at full speed close 0.17 m in a tick
TOUCH_GAP = 0.02  # m, gap below which bumpers count as touching
ITERATIONS = 10
SLOP = 0.002  # m of overlap left alone

CONTACT = np.dtype(
    [
        ("a", "i8"),  # robot, or -1 for a fixed structure
        ("b", "i8"),
        ("px", "f8"),
        ("py", "f8"),
        ("nx", "f8"),  # unit normal from a to b
        ("ny", "f8"),
        ("gap", "f8"),
        ("closing", "f8"),  # normal approach speed before the impulse,
        ("push_a", "f8"),  # and how much of it each side brought
        ("push_b", "f8"),
        ("line", "f8"),  # relative approach speed along the line between the robots' centres,
        ("line_a", "f8"),  # and each one's own speed toward the other along it
        ("line_b", "f8"),
        ("jn", "f8"),
        ("jt", "f8"),
    ],
    align=True,
)


@njit
def square(x, y, yaw, half, v, h):
    """Vertices (4, 2) and outward half-planes (4, 3) of a robot's bumper outline, CCW."""
    c, s = math.cos(yaw), math.sin(yaw)
    v[0, 0], v[0, 1] = x + half * (c - s), y + half * (s + c)
    v[1, 0], v[1, 1] = x + half * (-c - s), y + half * (-s + c)
    v[2, 0], v[2, 1] = x + half * (-c + s), y + half * (-s - c)
    v[3, 0], v[3, 1] = x + half * (c + s), y + half * (s - c)
    h[0, 0], h[0, 1] = -s, c
    h[1, 0], h[1, 1] = -c, -s
    h[2, 0], h[2, 1] = s, -c
    h[3, 0], h[3, 1] = c, s
    for k in range(4):
        h[k, 2] = h[k, 0] * v[k, 0] + h[k, 1] * v[k, 1]


@njit
def _best_face(h, nh, v, nv):
    """The face of one polygon that separates the other best: (gap, index)."""
    best, at = -1e18, 0
    for k in range(nh):
        low = 1e18
        for i in range(nv):
            low = min(low, h[k, 0] * v[i, 0] + h[k, 1] * v[i, 1])
        if low - h[k, 2] > best:
            best, at = low - h[k, 2], k
    return best, at


@njit
def polygon_gap(va, ha, na, vb, hb, nb):
    """(gap, nx, ny) with the normal pointing from a to b; a negative gap is an overlap."""
    ga, i = _best_face(ha, na, vb, nb)
    gb, j = _best_face(hb, nb, va, na)
    if ga >= gb:
        return ga, ha[i, 0], ha[i, 1]
    return gb, -hb[j, 0], -hb[j, 1]


@njit
def collide(va, ha, na, vb, hb, nb, a, b, out, count):
    """Append up to two contact points between convex polygons; returns the new count."""
    ga, i = _best_face(ha, na, vb, nb)
    if ga > LOOKAHEAD:
        return count
    gb, j = _best_face(hb, nb, va, na)
    if gb > LOOKAHEAD:
        return count
    # A small preference for one polygon keeps the reference face from flickering.
    if ga >= gb - 1e-3:
        vr, hr, nr, face, vi, hi, ni, sign = va, ha, na, i, vb, hb, nb, 1.0
    else:
        vr, hr, nr, face, vi, hi, ni, sign = vb, hb, nb, j, va, ha, na, -1.0
    nx, ny, off = hr[face, 0], hr[face, 1], hr[face, 2]
    low, inc = 1e18, 0
    for k in range(ni):
        d = hi[k, 0] * nx + hi[k, 1] * ny
        if d < low:
            low, inc = d, k
    x0, y0 = vi[inc, 0], vi[inc, 1]
    x1, y1 = vi[(inc + 1) % ni, 0], vi[(inc + 1) % ni, 1]
    tx, ty = -ny, nx
    lo = tx * vr[face, 0] + ty * vr[face, 1]
    hi_t = tx * vr[(face + 1) % nr, 0] + ty * vr[(face + 1) % nr, 1]
    s0, s1 = tx * x0 + ty * y0, tx * x1 + ty * y1
    t0, t1 = 0.0, 1.0
    if abs(s1 - s0) < 1e-12:
        if s0 < lo or s0 > hi_t:
            return count
    else:
        u, w = (lo - s0) / (s1 - s0), (hi_t - s0) / (s1 - s0)
        t0, t1 = max(t0, min(u, w)), min(t1, max(u, w))
        if t0 > t1:
            return count
    for t in (t0, t1):
        x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
        gap = nx * x + ny * y - off
        if gap <= LOOKAHEAD and count < MAX_CONTACTS:
            c = out[count]
            c.a, c.b = a, b
            c.nx, c.ny = sign * nx, sign * ny
            c.px, c.py = x - 0.5 * gap * nx, y - 0.5 * gap * ny
            c.gap, c.closing, c.jn, c.jt = gap, 0.0, 0.0, 0.0
            count += 1
    return count


@njit
def find_contacts(F, n, x, y, half, V, H, out):
    """Every contact within reach this tick. `V` and `H` hold the robots' `square`s."""
    count = 0
    for i in range(n):
        reach = half[i] * math.sqrt(2.0) + LOOKAHEAD
        for k in range(F.bound.shape[0]):
            bx, by, off = F.bound[k, 0], F.bound[k, 1], F.bound[k, 2]
            if off - bx * x[i] - by * y[i] > reach:
                continue
            first = second = -1
            g1 = g2 = LOOKAHEAD
            for q in range(4):
                g = off - bx * V[i, q, 0] - by * V[i, q, 1]
                if g < g1:
                    second, g2 = first, g1
                    first, g1 = q, g
                elif g < g2:
                    second, g2 = q, g
            for q, g in ((first, g1), (second, g2)):
                if q >= 0 and count < MAX_CONTACTS:
                    c = out[count]
                    c.a, c.b = -1, i
                    c.nx, c.ny, c.gap = -bx, -by, g
                    c.px, c.py = V[i, q, 0], V[i, q, 1]
                    c.closing = c.jn = c.jt = 0.0
                    count += 1
        for o in range(F.poly_n.shape[0]):
            near = True
            for k in range(F.poly_n[o]):
                if F.poly_h[o, k, 0] * x[i] + F.poly_h[o, k, 1] * y[i] - F.poly_h[o, k, 2] > reach:
                    near = False
                    break
            if near:
                count = collide(
                    F.poly_v[o], F.poly_h[o], F.poly_n[o], V[i], H[i], 4, -1, i, out, count
                )
        for j in range(i):
            r = reach + half[j] * math.sqrt(2.0)
            if (x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2 < r * r:
                count = collide(V[j], H[j], 4, V[i], H[i], 4, j, i, out, count)
    return count


@njit
def _relative(c, x, y, vx, vy, w):
    """Velocity of robot b's surface relative to a's at the contact point."""
    b = c.b
    ux = vx[b] - w[b] * (c.py - y[b])
    uy = vy[b] + w[b] * (c.px - x[b])
    a = c.a
    if a >= 0:
        ux -= vx[a] - w[a] * (c.py - y[a])
        uy -= vy[a] + w[a] * (c.px - x[a])
    return ux, uy


@njit
def solve_contacts(cs, count, dt, friction, x, y, vx, vy, w, mass, moi):
    """Sequential impulses on the velocities, in place. A contact still apart may close exactly
    its gap this tick; one that touches may not close at all."""
    for k in range(count):
        c = cs[k]
        ux, uy = _relative(c, x, y, vx, vy, w)
        c.closing = -(ux * c.nx + uy * c.ny)
        b = c.b
        bx, by = vx[b] - w[b] * (c.py - y[b]), vy[b] + w[b] * (c.px - x[b])
        c.push_b = max(-(bx * c.nx + by * c.ny), 0.0)
        c.push_a = max((bx - ux) * c.nx + (by - uy) * c.ny, 0.0)
        c.line = c.line_a = c.line_b = 0.0
        a = c.a
        if a >= 0:
            dx, dy = x[b] - x[a], y[b] - y[a]
            d = max(math.hypot(dx, dy), 1e-9)
            c.line_a = (vx[a] * dx + vy[a] * dy) / d
            c.line_b = -(vx[b] * dx + vy[b] * dy) / d
            c.line = c.line_a + c.line_b
    for _ in range(ITERATIONS):
        for k in range(count):
            c = cs[k]
            a, b, nx, ny = c.a, c.b, c.nx, c.ny
            rbx, rby = c.px - x[b], c.py - y[b]
            im_a = ii_a = rax = ray = 0.0
            if a >= 0:
                rax, ray = c.px - x[a], c.py - y[a]
                im_a, ii_a = 1.0 / mass[a], 1.0 / moi[a]
            im_b, ii_b = 1.0 / mass[b], 1.0 / moi[b]
            for tangent in (False, True):
                dx, dy = (-ny, nx) if tangent else (nx, ny)
                ux, uy = _relative(c, x, y, vx, vy, w)
                ca, cb = rax * dy - ray * dx, rbx * dy - rby * dx
                eff = im_a + im_b + ca * ca * ii_a + cb * cb * ii_b
                speed = ux * dx + uy * dy
                if tangent:
                    lim = friction * c.jn
                    new = min(max(c.jt - speed / eff, -lim), lim)
                    j, c.jt = new - c.jt, new
                else:
                    new = max(c.jn - (speed + max(c.gap, 0.0) / dt) / eff, 0.0)
                    j, c.jn = new - c.jn, new
                vx[b] += j * dx * im_b
                vy[b] += j * dy * im_b
                w[b] += j * cb * ii_b
                if a >= 0:
                    vx[a] -= j * dx * im_a
                    vy[a] -= j * dy * im_a
                    w[a] -= j * ca * ii_a


@njit
def separate(F, cs, count, x, y, yaw, half, mass, V, H):
    """Move robots out of any overlap left after integrating, without touching velocities."""
    for _ in range(4):
        moved = False
        last_a = last_b = -2
        for k in range(count):
            a, b = cs[k].a, cs[k].b
            if a < 0 or (a == last_a and b == last_b):
                continue
            last_a, last_b = a, b
            square(x[a], y[a], yaw[a], half[a], V[a], H[a])
            square(x[b], y[b], yaw[b], half[b], V[b], H[b])
            gap, nx, ny = polygon_gap(V[a], H[a], 4, V[b], H[b], 4)
            if gap < -SLOP:
                push = -gap - 0.5 * SLOP
                share = mass[b] / (mass[a] + mass[b])
                x[a] -= share * push * nx
                y[a] -= share * push * ny
                x[b] += (1.0 - share) * push * nx
                y[b] += (1.0 - share) * push * ny
                moved = True
        last_b = -2
        for k in range(count):
            b = cs[k].b
            if cs[k].a >= 0 or b == last_b:
                continue
            last_b = b
            square(x[b], y[b], yaw[b], half[b], V[b], H[b])
            for o in range(F.poly_n.shape[0]):
                gap, nx, ny = polygon_gap(F.poly_v[o], F.poly_h[o], F.poly_n[o], V[b], H[b], 4)
                if gap < -SLOP:
                    x[b] += (-gap - 0.5 * SLOP) * nx
                    y[b] += (-gap - 0.5 * SLOP) * ny
                    moved = True
            for q in range(F.bound.shape[0]):
                over = -1e9
                for i in range(4):
                    over = max(over, F.bound[q, 0] * V[b, i, 0] + F.bound[q, 1] * V[b, i, 1])
                over -= F.bound[q, 2]
                if over > SLOP:
                    x[b] -= (over - 0.5 * SLOP) * F.bound[q, 0]
                    y[b] -= (over - 0.5 * SLOP) * F.bound[q, 1]
                    moved = True
        if not moved:
            break
