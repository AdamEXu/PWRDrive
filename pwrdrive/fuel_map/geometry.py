"""Projection, visibility and the step from columns of yellow to the ground, shared by the real
pipeline and its fast imitation. Numba and numpy only.

A pose is (x, y, yaw, pitch, roll, z): field frame, pitch positive nose down, z the height of the
robot's origin above the carpet. An occluder is a box (x, y, half length, half width, yaw, height).
Image points are normalised: right and down over depth.
"""

from __future__ import annotations

import math

import numpy as np

from pwrdrive.jit_cache import nb

njit = nb.njit(cache=True, error_model="numpy")

BALL_R = 0.075
(
    C_X,
    C_Y,
    C_Z,
    C_YAW,
    C_PITCH,
    C_F,
    C_CX,
    C_CY,
    C_W,
    C_H,
    C_K1,
    C_K2,
    C_P1,
    C_P2,
    C_K3,
    C_U0,
    C_U1,
) = range(17)
CAM_SIZE = 17
P_X, P_Y, P_YAW, P_PITCH, P_ROLL, P_Z = range(6)
OCC_COLS = 120
OCC_MAX = 6
PILE_STEP = 0.1
BUMPER_TOP = 0.15
ROBOT_CORE = 0.6  # of the footprint: what stands above the bumpers and cannot be seen through


@njit
def camera_frame(cam, pose, m, o):
    """Fills `m` with the camera's right, down and forward axes in the field frame as columns and
    `o` with its position."""
    cy, sy = math.cos(cam[C_YAW]), math.sin(cam[C_YAW])
    cp, sp = math.cos(cam[C_PITCH]), math.sin(cam[C_PITCH])
    a, b = math.cos(pose[P_YAW]), math.sin(pose[P_YAW])
    c, d = math.cos(pose[P_PITCH]), math.sin(pose[P_PITCH])
    e, f = math.cos(pose[P_ROLL]), math.sin(pose[P_ROLL])
    r00, r01, r02 = a * c, a * d * f - b * e, a * d * e + b * f
    r10, r11, r12 = b * c, b * d * f + a * e, b * d * e - a * f
    r20, r21, r22 = -d, c * f, c * e
    axes = (
        (sy, -cy, 0.0),
        (-sp * cy, -sp * sy, -cp),
        (cy * cp, sy * cp, -sp),
    )
    for k in range(3):
        x, y, z = axes[k]
        m[0, k] = r00 * x + r01 * y + r02 * z
        m[1, k] = r10 * x + r11 * y + r12 * z
        m[2, k] = r20 * x + r21 * y + r22 * z
    x, y, z = cam[C_X], cam[C_Y], cam[C_Z]
    o[0] = pose[P_X] + r00 * x + r01 * y + r02 * z
    o[1] = pose[P_Y] + r10 * x + r11 * y + r12 * z
    o[2] = pose[P_Z] + r20 * x + r21 * y + r22 * z


@njit
def undistort(cam, u, v):
    x0 = (u - cam[C_CX]) / cam[C_F]
    y0 = (v - cam[C_CY]) / cam[C_F]
    k1, k2, p1, p2, k3 = cam[C_K1], cam[C_K2], cam[C_P1], cam[C_P2], cam[C_K3]
    if k1 == 0.0 and k2 == 0.0 and k3 == 0.0 and p1 == 0.0 and p2 == 0.0:
        return x0, y0
    x, y = x0, y0
    for _ in range(5):
        r2 = x * x + y * y
        radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        x, y = (x0 - dx) / radial, (y0 - dy) / radial
    return x, y


@njit
def to_plane(m, o, xn, yn, z):
    """Depth at which the ray through (xn, yn) reaches height `z`; negative if it never does."""
    dz = m[2, 0] * xn + m[2, 1] * yn + m[2, 2]
    if dz > -1e-4:
        return -1.0
    return (z - o[2]) / dz


@njit
def to_camera(m, o, x, y, z):
    dx, dy, dz = x - o[0], y - o[1], z - o[2]
    return (
        m[0, 0] * dx + m[1, 0] * dy + m[2, 0] * dz,
        m[0, 1] * dx + m[1, 1] * dy + m[2, 1] * dz,
        m[0, 2] * dx + m[1, 2] * dy + m[2, 2] * dz,
    )


@njit
def first_row(cam, m):
    """The highest image row that can show floor, whatever the tilt."""
    best = cam[C_H]
    for u in (0.0, cam[C_W] - 1.0):
        xn = (u - cam[C_CX]) / cam[C_F]
        if m[2, 1] > -1e-6:
            return 0
        yn = -(m[2, 0] * xn + m[2, 2]) / m[2, 1]
        best = min(best, yn * cam[C_F] + cam[C_CY])
    return int(max(0.0, min(best - 0.02 * cam[C_H], cam[C_H] - 1)))


@njit
def splat(grid, gx0, gy0, cell, x, y, w):
    fx, fy = (x - gx0) / cell - 0.5, (y - gy0) / cell - 0.5
    ix, iy = math.floor(fx), math.floor(fy)
    ax, ay = fx - ix, fy - iy
    ny, nx = grid.shape
    for jy, wy in ((iy, 1.0 - ay), (iy + 1, ay)):
        if 0 <= jy < ny:
            for jx, wx in ((ix, 1.0 - ax), (ix + 1, ax)):
                if 0 <= jx < nx:
                    grid[jy, jx] += w * wx * wy


@njit
def deposit(grid, gx0, gy0, cell, m, o, xn, top, bottom, width, max_range, pile_depth, min_size):
    """Puts one column of yellow, from `top` to `bottom`, on the ground, in balls.

    A column no taller than a ball is a slice through one, so its middle is the ball's centre and
    meets the plane one radius up. In a taller one the lowest ball stands where the bottom edge
    meets the floor, and the rest of the column covers floor behind it.
    """
    mid = 0.5 * (top + bottom)
    depth = to_plane(m, o, xn, mid, BALL_R)
    floor = to_plane(m, o, xn, bottom, 0.0)
    if floor <= 0.0:
        return 0.0
    lean = math.sqrt(1.0 + xn * xn)
    size = 2.0 * BALL_R / floor
    if bottom - top <= 1.35 * size:
        if depth <= 0.0 or depth * lean > max_range:
            return 0.0
        if bottom - top < min_size * 2.0 * BALL_R / depth:
            return 0.0
        w = width * depth / (2.0 * BALL_R)
        x = o[0] + depth * (m[0, 0] * xn + m[0, 1] * mid + m[0, 2])
        y = o[1] + depth * (m[1, 0] * xn + m[1, 1] * mid + m[1, 2])
        splat(grid, gx0, gy0, cell, x, y, w)
        return w
    if floor * lean > max_range:
        return 0.0
    w = width * floor / (2.0 * BALL_R)
    ux = m[0, 0] * xn + m[0, 1] * bottom + m[0, 2]
    uy = m[1, 0] * xn + m[1, 1] * bottom + m[1, 2]
    splat(grid, gx0, gy0, cell, o[0] + floor * ux, o[1] + floor * uy, w)
    total = w
    end = to_plane(m, o, xn, top, 1.5 * BALL_R)
    if end <= 0.0:
        end = 1e9
    end = min(end, max_range / lean, floor + pile_depth / lean)
    d = floor + 2.0 * BALL_R / lean
    step = PILE_STEP / lean
    while d < end:
        w = width * d / (2.0 * BALL_R) * PILE_STEP / (2.0 * BALL_R)
        splat(grid, gx0, gy0, cell, o[0] + d * ux, o[1] + d * uy, w)
        total += w
        d += step
    return total


@njit
def occlusion(cam, m, o, boxes, occ_n, occ_depth, occ_top):
    """For each of OCC_COLS image columns, the boxes its ray meets: depth of the near face and the
    level-frame image height of the edge below which everything farther is hidden."""
    f, cx, w = cam[C_F], cam[C_CX], cam[C_W]
    fx, fy = m[0, 2], m[1, 2]
    n = math.hypot(fx, fy)
    fx, fy = fx / n, fy / n
    rx, ry = fy, -fx
    cols = occ_n.shape[0]
    for c in range(cols):
        occ_n[c] = 0
    pitch = w / cols
    for k in range(boxes.shape[0]):
        hx, hy, height = boxes[k, 2], boxes[k, 3], boxes[k, 5]
        if height <= 0.0:
            continue
        dx, dy = boxes[k, 0] - o[0], boxes[k, 1] - o[1]
        rad = math.hypot(hx, hy)
        depth = dx * fx + dy * fy
        side = dx * rx + dy * ry
        if depth < -rad:
            continue
        c0, c1 = 0, cols
        dist = math.hypot(depth, side)
        if dist > rad * 1.01:
            a, half = math.atan2(side, depth), math.asin(rad / dist)
            if a - half > 1.4 or a + half < -1.4:
                continue
            if a - half > -1.4:
                c0 = max(0, int((math.tan(a - half) * f + cx) / pitch) - 1)
            if a + half < 1.4:
                c1 = min(cols, int((math.tan(a + half) * f + cx) / pitch) + 2)
        cb, sb = math.cos(boxes[k, 4]), math.sin(boxes[k, 4])
        ox, oy = -(dx * cb + dy * sb), -(dy * cb - dx * sb)
        for c in range(c0, c1):
            xn = ((c + 0.5) * pitch - cx) / f
            vx, vy = fx + xn * rx, fy + xn * ry
            ax, ay = vx * cb + vy * sb, vy * cb - vx * sb
            ax = ax if abs(ax) > 1e-9 else 1e-9
            ay = ay if abs(ay) > 1e-9 else 1e-9
            t0, t1 = (-hx - ox) / ax, (hx - ox) / ax
            s0, s1 = (-hy - oy) / ay, (hy - oy) / ay
            near, far = max(min(t0, t1), min(s0, s1)), min(max(t0, t1), max(s0, s1))
            if near > far or near <= 0.0 or occ_n[c] == OCC_MAX:
                continue
            j = occ_n[c]
            occ_depth[c, j] = near
            occ_top[c, j] = (o[2] - height) / (far if height < o[2] else near)
            occ_n[c] = j + 1


@njit
def robot_boxes(robots, core, out):
    """Each robot as two occluders, its bumpers and its core."""
    n = robots.shape[0]
    for k in range(n):
        out[k] = robots[k]
        out[n + k] = robots[k]
        out[k, 5] = min(BUMPER_TOP, robots[k, 5])
        out[n + k, 2] *= core
        out[n + k, 3] *= core


@njit
def hidden_below(occ_n, occ_depth, occ_top, c, depth):
    """Image height below which a thing at `depth` in column `c` is hidden; 1e9 if nothing is."""
    top = 1e9
    for j in range(occ_n[c]):
        if occ_depth[c, j] < depth:
            top = min(top, occ_top[c, j])
    return top


@njit
def window(cam, m, o, gx0, gy0, cell, shape, max_range):
    """Rows and columns of the grid that hold everything a camera can see or put there."""
    fx, fy = m[0, 2], m[1, 2]
    n = math.hypot(fx, fy)
    fx, fy = fx / n, fy / n
    side = 1.1 * max(cam[C_CX], cam[C_W] - cam[C_CX]) / cam[C_F] + 0.1
    x0 = x1 = y0 = y1 = 0.0
    for t in (-side, 0.0, side):
        lean = max_range / math.sqrt(1.0 + t * t)
        for along in (lean, max_range):
            x, y = along * (fx + t * fy), along * (fy - t * fx)
            x0, x1, y0, y1 = min(x0, x), max(x1, x), min(y0, y), max(y1, y)
    pad = 2.0 * cell
    return (
        max(0, int((o[1] + y0 - pad - gy0) / cell)),
        min(shape[0], int((o[1] + y1 + pad - gy0) / cell) + 1),
        max(0, int((o[0] + x0 - pad - gx0) / cell)),
        min(shape[1], int((o[0] + x1 + pad - gx0) / cell) + 1),
    )


@njit
def mark_visible(seen, gx0, gy0, cell, cam, m, o, occ_n, occ_depth, occ_top, max_range, value):
    """Marks cells where the centre of a ball on the floor would be in the image and not hidden."""
    f, cx, cy, w, h = cam[C_F], cam[C_CX], cam[C_CY], cam[C_W], cam[C_H]
    iy0, iy1, ix0, ix1 = window(cam, m, o, gx0, gy0, cell, seen.shape, max_range)
    scale = occ_n.shape[0] / w
    drop = o[2] - BALL_R
    for iy in range(iy0, iy1):
        y = gy0 + (iy + 0.5) * cell
        for ix in range(ix0, ix1):
            x = gx0 + (ix + 0.5) * cell
            dx, dy = x - o[0], y - o[1]
            if dx * dx + dy * dy > max_range * max_range:
                continue
            a, b, d = to_camera(m, o, x, y, BALL_R)
            if d < 0.05:
                continue
            u, v = f * a / d + cx, f * b / d + cy
            if u < cam[C_U0] or u >= cam[C_U1] or v < 0.0 or v >= h:
                continue
            if drop / d > hidden_below(occ_n, occ_depth, occ_top, int(u * scale), d):
                continue
            seen[iy, ix] = value


@njit
def fade(amount, seen, keep):
    for i in range(amount.shape[0]):
        for j in range(amount.shape[1]):
            amount[i, j] *= keep
            seen[i, j] *= keep


@njit
def remember(amount, seen, taken, t, new, looked, gain, keep):
    """The image taken at `t` into the memory: cells it covers move toward it by `gain`, the others
    fade. `taken` is when the newest image of each cell was; an older one does not change it."""
    for i in range(amount.shape[0]):
        for j in range(amount.shape[1]):
            if (looked[i, j] > 0.0 or new[i, j] > 0.0) and taken[i, j] <= t:
                taken[i, j] = t
                g = gain if seen[i, j] > 0.05 else 1.0
                amount[i, j] += g * (new[i, j] - amount[i, j])
                seen[i, j] = 1.0
            else:
                amount[i, j] *= keep
                seen[i, j] *= keep


@njit
def view(amount, seen, gx0, gy0, mcell, x, y, yaw, cell, out):
    """The memory as a grid with the robot in the centre. `out` is (2, size, size): balls per cell
    and how surely the cell is known, 1 now to 0 never seen or long ago. Rows run along y."""
    size = out.shape[1]
    ny, nx = amount.shape
    c, s = math.cos(yaw), math.sin(yaw)
    sub = max(1, int(round(cell / mcell)))
    area = (cell / (mcell * sub)) ** 2
    for i in range(size):
        for j in range(size):
            a = b = 0.0
            for p in range(sub):
                py = (i - size / 2 + (p + 0.5) / sub) * cell
                for q in range(sub):
                    px = (j - size / 2 + (q + 0.5) / sub) * cell
                    fx = (x + c * px - s * py - gx0) / mcell - 0.5
                    fy = (y + s * px + c * py - gy0) / mcell - 0.5
                    ix, iy = math.floor(fx), math.floor(fy)
                    ax, ay = fx - ix, fy - iy
                    for jy, wy in ((iy, 1.0 - ay), (iy + 1, ay)):
                        if 0 <= jy < ny:
                            for jx, wx in ((ix, 1.0 - ax), (ix + 1, ax)):
                                if 0 <= jx < nx:
                                    a += amount[jy, jx] * wx * wy
                                    b += seen[jy, jx] * wx * wy
            out[0, i, j] = a * area
            out[1, i, j] = b / (sub * sub)


def memory_shape(length: float, width: float, cell: float) -> tuple[int, int]:
    return int(np.ceil(width / cell)), int(np.ceil(length / cell))
