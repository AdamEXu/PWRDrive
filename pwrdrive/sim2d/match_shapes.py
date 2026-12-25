"""Where MuJoCo's shapes touch: spheres, upright and turned boxes, and the intake's capsule.

Every function writes contacts as rows (point, normal from a to b, gap) and returns how many.
"""

from __future__ import annotations

import math

import numpy as np

from pwrdrive.jit_cache import nb

njit = nb.njit(cache=True, error_model="numpy", fastmath=False)
inline = nb.njit(cache=True, error_model="numpy", fastmath=False, inline="always")

EDGE_BIAS = 1e-4  # m an edge pair must beat the best face by, or parallel boxes flicker


@inline
def matrix(q, R):
    w, x, y, z = q[0], q[1], q[2], q[3]
    R[0] = w * w + x * x - y * y - z * z
    R[4] = w * w - x * x + y * y - z * z
    R[8] = w * w - x * x - y * y + z * z
    R[1], R[2] = 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)
    R[3], R[5] = 2.0 * (x * y + w * z), 2.0 * (y * z - w * x)
    R[6], R[7] = 2.0 * (x * z - w * y), 2.0 * (y * z + w * x)


@inline
def to_world(R, x, y, z):
    return (R[0] * x + R[1] * y + R[2] * z, R[3] * x + R[4] * y + R[5] * z,
            R[6] * x + R[7] * y + R[8] * z)  # fmt: skip


@inline
def to_local(R, x, y, z):
    return (R[0] * x + R[3] * y + R[6] * z, R[1] * x + R[4] * y + R[7] * z,
            R[2] * x + R[5] * y + R[8] * z)  # fmt: skip


@inline
def put(out, n, px, py, pz, nx, ny, nz, gap):
    c = out[n]
    c[0], c[1], c[2], c[3], c[4], c[5], c[6] = px, py, pz, nx, ny, nz, gap
    return n + 1


@njit
def sphere_box(x, y, z, r, C, R, h, out, n):
    """The sphere is a."""
    lx, ly, lz = to_local(R, x - C[0], y - C[1], z - C[2])
    if abs(lx) > h[0] + r or abs(ly) > h[1] + r or abs(lz) > h[2] + r:
        return n
    kx, ky, kz = (min(max(lx, -h[0]), h[0]), min(max(ly, -h[1]), h[1]), min(max(lz, -h[2]), h[2]))
    dx, dy, dz = kx - lx, ky - ly, kz - lz
    d = math.sqrt(dx * dx + dy * dy + dz * dz)
    if d >= r:
        return n
    if d > 1e-12:
        gap = d - r
        dx, dy, dz = dx / d, dy / d, dz / d
    else:
        ex, ey, ez = h[0] - abs(lx), h[1] - abs(ly), h[2] - abs(lz)
        dx = dy = dz = 0.0
        if ex <= ey and ex <= ez:
            gap, dx = -ex - r, -math.copysign(1.0, lx)
        elif ey <= ez:
            gap, dy = -ey - r, -math.copysign(1.0, ly)
        else:
            gap, dz = -ez - r, -math.copysign(1.0, lz)
    nx, ny, nz = to_world(R, dx, dy, dz)
    t = r + 0.5 * gap
    return put(out, n, x + nx * t, y + ny * t, z + nz * t, nx, ny, nz, gap)


@njit
def sphere_sphere(ax, ay, az, ra, bx, by, bz, rb, out, n):
    dx, dy, dz = bx - ax, by - ay, bz - az
    d = math.sqrt(dx * dx + dy * dy + dz * dz)
    if d >= ra + rb:
        return n
    if d < 1e-9:
        dx, dy, dz, d = 1.0, 0.0, 0.0, 1.0
        gap = -(ra + rb)
    else:
        gap = d - ra - rb
    nx, ny, nz = dx / d, dy / d, dz / d
    t = ra + 0.5 * gap
    return put(out, n, ax + nx * t, ay + ny * t, az + nz * t, nx, ny, nz, gap)


@njit
def _gap2(px, py, pz, h):
    """Squared distance of a point in the box's frame, negative depth inside."""
    dx, dy, dz = max(abs(px) - h[0], 0.0), max(abs(py) - h[1], 0.0), max(abs(pz) - h[2], 0.0)
    s = dx * dx + dy * dy + dz * dz
    if s > 0.0:
        return s
    return -min(h[0] - abs(px), h[1] - abs(py), h[2] - abs(pz))


@njit
def capsule_box(P, A, half, r, C, R, h, out, n):
    """Capsule a with centre P and unit axis A against a box."""
    px, py, pz = to_local(R, P[0] - C[0], P[1] - C[1], P[2] - C[2])
    ax, ay, az = to_local(R, A[0], A[1], A[2])
    if (abs(px) > h[0] + r + half * abs(ax) or abs(py) > h[1] + r + half * abs(ay)
            or abs(pz) > h[2] + r + half * abs(az)):  # fmt: skip
        return n
    lo, hi = -half, half
    for _ in range(40):
        a, b = lo + 0.382 * (hi - lo), hi - 0.382 * (hi - lo)
        if (_gap2(px + a * ax, py + a * ay, pz + a * az, h)
                <= _gap2(px + b * ax, py + b * ay, pz + b * az, h)):  # fmt: skip
            hi = b
        else:
            lo = a
        if hi - lo < 1e-5:
            break
    t = 0.5 * (lo + hi)
    at = _gap2(px + t * ax, py + t * ay, pz + t * az, h)
    for e in (-half, half):
        if _gap2(px + e * ax, py + e * ay, pz + e * az, h) <= at + 1e-9:
            t = e
            break
    far = half if t < 0.0 else -half
    if abs(t) > half - 1e-4 or at >= r * r:
        ends = (t, far)
    else:
        a = _gap2(px - half * ax, py - half * ay, pz - half * az, h)
        b = _gap2(px + half * ax, py + half * ay, pz + half * az, h)
        ends = (t, -half if a < b else half)
    for e in ends:
        n = sphere_box(P[0] + e * A[0], P[1] + e * A[1], P[2] + e * A[2], r, C, R, h, out, n)
    return n


@njit
def capsule_capsule(P, A, Q, B, half, r, out, n):
    """Two capsules of one size."""
    dx, dy, dz = P[0] - Q[0], P[1] - Q[1], P[2] - Q[2]
    if dx * dx + dy * dy + dz * dz > 4.0 * (half + r) ** 2:
        return n
    b = A[0] * B[0] + A[1] * B[1] + A[2] * B[2]
    u = -(A[0] * dx + A[1] * dy + A[2] * dz)
    v = B[0] * dx + B[1] * dy + B[2] * dz
    det = 1.0 - b * b
    if det > 1e-9:
        s, t = (u + b * v) / det, (v + b * u) / det
        s = min(max(s, -half), half)
        t = min(max(b * s + v, -half), half)
        s = min(max(b * t + u, -half), half)
        return sphere_sphere(
            P[0] + s * A[0],
            P[1] + s * A[1],
            P[2] + s * A[2],
            r,
            Q[0] + t * B[0],
            Q[1] + t * B[1],
            Q[2] + t * B[2],
            r,
            out,
            n,
        )
    first = n
    for s in (-half, half):
        t = min(max(b * s + v, -half), half)
        n = sphere_sphere(P[0] + s * A[0], P[1] + s * A[1], P[2] + s * A[2], r,
                          Q[0] + t * B[0], Q[1] + t * B[1], Q[2] + t * B[2], r, out, n)  # fmt: skip
    return min(n, first + 2)


@njit
def _clip(poly, n, k, limit, sign, out):
    """Cut a polygon at sign * p[k] <= limit."""
    m = 0
    for q in range(n):
        a, b = poly[q], poly[(q + 1) % n]
        da, db = sign * a[k] - limit, sign * b[k] - limit
        if da <= 0.0:
            out[m] = a
            m += 1
        if (da < 0.0 < db) or (db < 0.0 < da):
            t = da / (da - db)
            for c in range(3):
                out[m, c] = a[c] + t * (b[c] - a[c])
            m += 1
    return m


@njit
def box_box(A, Ra, ha, B, Rb, hb, out, n, work):
    """Separating axes, then the incident face cut to the reference face, as MuJoCo does it."""
    dx, dy, dz = B[0] - A[0], B[1] - A[1], B[2] - A[2]
    best, code = -1e18, -1
    for k in range(3):
        s = abs(dx * Ra[k] + dy * Ra[3 + k] + dz * Ra[6 + k]) - ha[k]
        for j in range(3):
            s -= hb[j] * abs(Ra[k] * Rb[j] + Ra[3 + k] * Rb[3 + j] + Ra[6 + k] * Rb[6 + j])
        if s >= 0.0:
            return n
        if s > best:
            best, code = s, k
    for k in range(3):
        s = abs(dx * Rb[k] + dy * Rb[3 + k] + dz * Rb[6 + k]) - hb[k]
        for j in range(3):
            s -= ha[j] * abs(Rb[k] * Ra[j] + Rb[3 + k] * Ra[3 + j] + Rb[6 + k] * Ra[6 + j])
        if s >= 0.0:
            return n
        if s > best + 1e-9:
            best, code = s, 3 + k
    ex = ey = ez = 0.0
    for i in range(3):
        ux, uy, uz = Ra[i], Ra[3 + i], Ra[6 + i]
        for j in range(3):
            vx, vy, vz = Rb[j], Rb[3 + j], Rb[6 + j]
            cx, cy, cz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            size = math.sqrt(cx * cx + cy * cy + cz * cz)
            if size < 1e-5:
                continue
            cx, cy, cz = cx / size, cy / size, cz / size
            s = abs(dx * cx + dy * cy + dz * cz)
            for k in range(3):
                s -= ha[k] * abs(cx * Ra[k] + cy * Ra[3 + k] + cz * Ra[6 + k])
                s -= hb[k] * abs(cx * Rb[k] + cy * Rb[3 + k] + cz * Rb[6 + k])
            if s >= 0.0:
                return n
            if s > best + EDGE_BIAS:
                best, code = s, 6 + 3 * i + j
                ex, ey, ez = cx, cy, cz
    if code >= 6:
        i, j = divmod(code - 6, 3)
        if ex * dx + ey * dy + ez * dz < 0.0:
            ex, ey, ez = -ex, -ey, -ez
        pa, pb = work[0, 0], work[0, 1]
        for c in range(3):
            pa[c], pb[c] = A[c], B[c]
        for k in range(3):
            if k != i:
                s = math.copysign(ha[k], ex * Ra[k] + ey * Ra[3 + k] + ez * Ra[6 + k])
                for c in range(3):
                    pa[c] += s * Ra[3 * c + k]
            if k != j:
                s = -math.copysign(hb[k], ex * Rb[k] + ey * Rb[3 + k] + ez * Rb[6 + k])
                for c in range(3):
                    pb[c] += s * Rb[3 * c + k]
        rx, ry, rz = pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]
        ax, ay, az, bx, by, bz = Ra[i], Ra[3 + i], Ra[6 + i], Rb[j], Rb[3 + j], Rb[6 + j]
        ab = ax * bx + ay * by + az * bz
        u, v = -(ax * rx + ay * ry + az * rz), bx * rx + by * ry + bz * rz
        det = max(1.0 - ab * ab, 1e-12)
        s, t = (u + ab * v) / det, (v + ab * u) / det
        return put(out, n, 0.5 * (pa[0] + s * ax + pb[0] + t * bx),
                   0.5 * (pa[1] + s * ay + pb[1] + t * by),
                   0.5 * (pa[2] + s * az + pb[2] + t * bz), ex, ey, ez, best)  # fmt: skip
    if code < 3:
        P, Rp, hp, Q, Rq, hq, k, flip = A, Ra, ha, B, Rb, hb, code, 1.0
    else:
        P, Rp, hp, Q, Rq, hq, k, flip = B, Rb, hb, A, Ra, ha, code - 3, -1.0
    ox, oy, oz = to_local(Rp, Q[0] - P[0], Q[1] - P[1], Q[2] - P[2])
    side = math.copysign(1.0, ox if k == 0 else (oy if k == 1 else oz))
    nx, ny, nz = side * Rp[k], side * Rp[3 + k], side * Rp[6 + k]
    low, face = 1e18, 0
    for j in range(3):
        d = nx * Rq[j] + ny * Rq[3 + j] + nz * Rq[6 + j]
        if -abs(d) < low:
            low, face = -abs(d), j
    d = nx * Rq[face] + ny * Rq[3 + face] + nz * Rq[6 + face]
    out_sign = -math.copysign(1.0, d)
    f1, f2 = (face + 1) % 3, (face + 2) % 3
    poly, other = work[0], work[1]
    m = 0
    for s1, s2 in ((1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)):
        qx = (
            Q[0]
            - P[0]
            + out_sign * hq[face] * Rq[face]
            + s1 * hq[f1] * Rq[f1]
            + s2 * hq[f2] * Rq[f2]
        )
        qy = (Q[1] - P[1] + out_sign * hq[face] * Rq[3 + face] + s1 * hq[f1] * Rq[3 + f1]
              + s2 * hq[f2] * Rq[3 + f2])  # fmt: skip
        qz = (Q[2] - P[2] + out_sign * hq[face] * Rq[6 + face] + s1 * hq[f1] * Rq[6 + f1]
              + s2 * hq[f2] * Rq[6 + f2])  # fmt: skip
        poly[m, 0], poly[m, 1], poly[m, 2] = to_local(Rp, qx, qy, qz)
        m += 1
    for axis in range(3):
        if axis == k:
            continue
        m = _clip(poly, m, axis, hp[axis], 1.0, other)
        if m == 0:
            return n
        m = _clip(other, m, axis, hp[axis], -1.0, poly)
        if m == 0:
            return n
    first = n
    for q in range(m):
        gap = side * poly[q, k] - hp[k]
        if gap >= 0.0 or n - first >= 8:
            continue
        gx, gy, gz = to_world(Rp, poly[q, 0], poly[q, 1], poly[q, 2])
        gx, gy, gz = (
            P[0] + gx - 0.5 * gap * nx,
            P[1] + gy - 0.5 * gap * ny,
            P[2] + gz - 0.5 * gap * nz,
        )
        twin = False
        for e in range(first, n):
            twin |= abs(out[e, 0] - gx) + abs(out[e, 1] - gy) + abs(out[e, 2] - gz) < 1e-6
        if not twin:
            n = put(out, n, gx, gy, gz, flip * nx, flip * ny, flip * nz, gap)
    return n


@njit
def box_floor(A, R, h, out, n):
    """A box over the carpet, which is a: up to four corners."""
    first = n
    for s in range(8):
        x, y, z = to_world(R, h[0] if s & 1 else -h[0], h[1] if s & 2 else -h[1],
                           h[2] if s & 4 else -h[2])  # fmt: skip
        if A[2] + z < 0.0 and z <= 0.0 and n - first < 4:
            n = put(out, n, A[0] + x, A[1] + y, 0.5 * (A[2] + z), 0.0, 0.0, 1.0, A[2] + z)
    return n


def scratch() -> np.ndarray:
    return np.empty((2, 16, 3))
