"""Which places on a grid of cells are connected."""

from __future__ import annotations

import numpy as np

from pwrdrive.jit_cache import nb


@nb.njit(cache=True)
def _spread(out, open_, queue, head, tail):
    nx, ny = out.shape
    while head < tail:
        i, j = queue[head]
        head += 1
        for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= a < nx and 0 <= b < ny and open_[a, b] and not out[a, b]:
                out[a, b] = out[i, j]
                queue[tail] = a, b
                tail += 1


@nb.njit("i8[:, ::1](b1[:, ::1], b1[:, ::1])", cache=True)
def parts(free, passable):
    """The number, from 1, of the connected part of `free` that each cell is in or, for one that
    is only `passable`, nearest to; 0 where there is none."""
    nx, ny = free.shape
    out = np.zeros((nx, ny), np.int64)
    queue = np.empty((nx * ny, 2), np.int64)
    count = 0
    for i in range(nx):
        for j in range(ny):
            if free[i, j] and not out[i, j]:
                count += 1
                out[i, j] = count
                queue[0] = i, j
                _spread(out, free, queue, 0, 1)
    tail = 0
    for i in range(nx):
        for j in range(ny):
            if out[i, j]:
                queue[tail] = i, j
                tail += 1
    _spread(out, passable, queue, 0, tail)
    return out


@nb.njit("i8[::1](b1[:, ::1], f8, f8, f8, f8, f8, f8[:, ::1], f8)", cache=True)
def nearest_cell(spots, cell, x, y, x0, y0, robots, room):
    """The cell of `spots` whose centre is nearest to (x, y), at least `room` from each of
    `robots`; a quarter of its distance from (x0, y0) counts too while there are any, so as not
    to go round them for little. (-1, -1) if there is none."""
    best, at = np.inf, np.array([-1, -1])
    pull = 0.25 if len(robots) else 0.0
    for i in range(spots.shape[0]):
        for j in range(spots.shape[1]):
            if not spots[i, j]:
                continue
            cx, cy = (i + 0.5) * cell, (j + 0.5) * cell
            d = np.hypot(cx - x, cy - y) + pull * np.hypot(cx - x0, cy - y0)
            if d >= best:
                continue
            for k in range(robots.shape[0]):
                if np.hypot(robots[k, 0] - cx, robots[k, 1] - cy) < room:
                    break
            else:
                best, at[0], at[1] = d, i, j
    return at
