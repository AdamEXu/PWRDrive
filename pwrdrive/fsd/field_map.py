"""The fixed structures as the simulator collides with them, and routes around them."""

from __future__ import annotations

import heapq
import math

import mujoco
import numba as nb
import numpy as np

CELL = 0.1
HALF = 0.457  # m, half the bumper square
REACH = 0.636  # m, robot centre to the front of the deployed intake
NEED = 0.60  # m, centre clearance the smoothed path is pushed out to
STAND = 0.75  # m, centre clearance in which the robot can turn right round, intake out
FITS = 0.48  # m, centre clearance in which it can stand at all
ROOM_WITHIN = 0.5  # m a given point is moved at most
OUTSIDE = 1  # cell kinds
STRUCTURE = 2
BUMP = 3

RES = 0.05  # m, cells of the grid the look-ahead reads

njit = nb.njit(cache=True, error_model="numpy")


@njit
def _signed(rects, x, y):
    """Distance from a point to the nearest rectangle, negative inside, and which one."""
    best, which = 1e9, -1
    for k in range(rects.shape[0]):
        dx = max(rects[k, 0] - x, x - rects[k, 2])
        dy = max(rects[k, 1] - y, y - rects[k, 3])
        d = max(dx, dy) if dx <= 0.0 and dy <= 0.0 else math.hypot(max(dx, 0.0), max(dy, 0.0))
        if d < best:
            best, which = d, k
    return best, which


@njit
def clearance_at(rects, x, y):
    return _signed(rects, x, y)[0]


@njit
def away(rects, x, y):
    """Unit direction in which the clearance grows fastest."""
    e = 0.02
    gx = _signed(rects, x + e, y)[0] - _signed(rects, x - e, y)[0]
    gy = _signed(rects, x, y + e)[0] - _signed(rects, x, y - e)[0]
    n = math.hypot(gx, gy)
    return (0.0, 0.0) if n < 1e-9 else (gx / n, gy / n)


@njit
def clearance_grid(rects, length, width):
    nx, ny = int(length / RES) + 3, int(width / RES) + 3
    out = np.empty((nx, ny))
    for i in range(nx):
        for j in range(ny):
            out[i, j] = clearance_at(rects, i * RES, j * RES)
    return out


@njit
def _grids(rects, n_solid, nx, ny):
    clear = np.empty((nx, ny))
    kind = np.zeros((nx, ny), np.int8)
    for i in range(nx):
        for j in range(ny):
            x, y = (i + 0.5) * CELL, (j + 0.5) * CELL
            clear[i, j], _ = _signed(rects, x, y)
            if _signed(rects[:n_solid], x, y)[0] <= 0.0:
                kind[i, j] = STRUCTURE
            elif clear[i, j] <= 0.0:
                kind[i, j] = BUMP
    return clear, kind


@njit
def _static_cost(clear, kind):
    """Cost of a metre in each cell. Cells the robot does not fit in stay passable at a high
    price, so that there is a way out from wherever it is engaged."""
    out = np.empty(clear.shape)
    for i in range(clear.shape[0]):
        for j in range(clear.shape[1]):
            c = clear[i, j]
            if kind[i, j] == STRUCTURE:
                out[i, j] = np.inf
            elif kind[i, j] == BUMP:
                out[i, j] = 40.0
            elif c < 0.48:
                out[i, j] = 25.0
            else:
                out[i, j] = 1.0 + 2.5 * max(0.0, (0.85 - c) / 0.37) ** 2
    return out


@njit
def _dijkstra(cost, gi, gj):
    nx, ny = cost.shape
    dist = np.full((nx, ny), np.inf)
    dist[gi, gj] = 0.0
    heap = [(0.0, gi, gj)]
    while heap:
        d, i, j = heapq.heappop(heap)
        if d > dist[i, j]:
            continue
        for di in range(-1, 2):
            for dj in range(-1, 2):
                a, b = i + di, j + dj
                if (di == 0 and dj == 0) or a < 0 or b < 0 or a >= nx or b >= ny:
                    continue
                if not np.isfinite(cost[a, b]):
                    continue
                if di != 0 and dj != 0 and not (
                    np.isfinite(cost[i, b]) and np.isfinite(cost[a, j])
                ):
                    continue
                step = CELL * math.hypot(di, dj) * 0.5 * (
                    min(cost[i, j], 1e3) + min(cost[a, b], 1e3)
                )
                if d + step < dist[a, b]:
                    dist[a, b] = d + step
                    heapq.heappush(heap, (d + step, a, b))
    return dist


@njit
def _descend(dist, i, j, limit):
    out = np.empty((limit, 2))
    n = 0
    while n < limit:
        out[n, 0], out[n, 1] = (i + 0.5) * CELL, (j + 0.5) * CELL
        n += 1
        if dist[i, j] <= 0.0:
            break
        best, bi, bj = dist[i, j], i, j
        for di in range(-1, 2):
            for dj in range(-1, 2):
                a, b = i + di, j + dj
                if 0 <= a < dist.shape[0] and 0 <= b < dist.shape[1] and dist[a, b] < best:
                    best, bi, bj = dist[a, b], a, b
        if bi == i and bj == j:
            break
        i, j = bi, bj
    return out[:n]


@njit
def _add_robots(cost, robots, x, y):
    """Price the cells around where each other robot will be when ours could get there."""
    out = cost.copy()
    nx, ny = cost.shape
    for r in range(robots.shape[0]):
        rx, ry, vx, vy = robots[r]
        t = min(1.2, math.hypot(rx - x, ry - y) / 2.5)
        for px, py in ((rx, ry), (rx + vx * t, ry + vy * t)):
            for i in range(max(0, int((px - 1.6) / CELL)), min(nx, int((px + 1.6) / CELL) + 1)):
                for j in range(max(0, int((py - 1.6) / CELL)), min(ny, int((py + 1.6) / CELL) + 1)):
                    d = math.hypot((i + 0.5) * CELL - px, (j + 0.5) * CELL - py)
                    if d < 0.95:
                        out[i, j] += 40.0
                    elif d < 1.05:
                        out[i, j] += 14.0
                    elif d < 1.6:
                        out[i, j] += 4.0 * (1.6 - d) / 0.55
    return out


def _lane(roofs, legs) -> tuple[float, float, float, float]:
    """The floor of a trench between its legs, or the leg and the wall, as long as the legs are."""
    x0, y0, _, _ = np.min(roofs, axis=0)
    _, _, x1, y1 = np.max(roofs, axis=0)
    for a, b, c, d in legs:
        x0, x1 = min(x0, a), max(x1, c)
        if (b + d) > (y0 + y1):
            y1 = min(y1, b)
        else:
            y0 = max(y0, d)
    return float(x0), float(y0), float(x1), float(y1)


class FieldMap:
    def __init__(self, model: mujoco.MjModel):
        """Read from the compiled model, not the field file: the bump colliders are longer than
        the bumps drawn, and it is the colliders the robot meets."""
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        solid, bumps, self.roofs = [], [], []
        spans, legs = {}, {}
        for g in range(model.ngeom):
            name = model.geom(g).name
            if model.geom_bodyid[g] != 0 or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
                continue
            if not model.geom_contype[g]:
                continue
            c = data.geom_xpos[g]
            e = np.abs(data.geom_xmat[g].reshape(3, 3)) @ model.geom_size[g]
            rect = (c[0] - e[0], c[1] - e[1], c[0] + e[0], c[1] + e[1])
            trench = "_".join(name.split("_")[:3])
            if name.endswith("_ceiling"):
                self.roofs.append(rect)
                spans.setdefault(trench, []).append(rect)
            elif c[2] - e[2] < 0.5 and c[2] + e[2] > 0.05:
                (bumps if name.startswith("bump") else solid).append(rect)
                if "_leg_" in name:
                    legs.setdefault(trench, []).append(rect)
        self.trenches = [_lane(spans[k], legs[k]) for k in spans]
        walls = [r for r in solid if r[2] - r[0] > 5.0 or r[3] - r[1] > 5.0]
        self.length = max(r[0] for r in walls)
        self.width = max(r[1] for r in walls)
        self.n_solid = len(solid)
        self.rects = np.array(solid + bumps, dtype=float)
        self.solid = self.rects[: self.n_solid]
        self.bumps = np.array(bumps, dtype=float).reshape(-1, 4)
        spans: dict[tuple, list] = {}
        for x0, y0, x1, y1 in bumps:
            spans.setdefault((x0 > self.length / 2.0, round(y0, 1)), []).append((x0, y0, x1, y1))
        self.bump_spans = [
            (*np.min(b, axis=0)[:2], *np.max(b, axis=0)[2:]) for b in spans.values()
        ]
        self.near = clearance_grid(self.rects, self.length, self.width)
        self.nx, self.ny = math.ceil(self.length / CELL), math.ceil(self.width / CELL)
        self.clear, self.kind = _grids(self.rects, self.n_solid, self.nx, self.ny)
        self.static = _static_cost(self.clear, self.kind)

    def cell(self, x: float, y: float) -> tuple[int, int]:
        """The cell of a point, or the nearest one that is not inside a structure."""
        i = min(max(int(x / CELL), 0), self.nx - 1)
        j = min(max(int(y / CELL), 0), self.ny - 1)
        if self.kind[i, j] != STRUCTURE:
            return i, j
        free = np.argwhere(self.kind != STRUCTURE)
        k = np.argmin(((free - (i, j)) ** 2).sum(axis=1))
        return int(free[k, 0]), int(free[k, 1])

    def clearance(self, x: float, y: float) -> float:
        return float(clearance_at(self.rects, x, y))

    def solid_clearance(self, x: float, y: float) -> float:
        return float(clearance_at(self.solid, x, y))

    def make_room(self, x: float, y: float) -> tuple[float, float]:
        """The nearest point with room to stand turned any way, if one is near; else (x, y)."""
        if self.clearance(x, y) >= STAND:
            return x, y
        i, j = np.nonzero(self.clear >= STAND)
        spots = np.column_stack(((i + 0.5) * CELL, (j + 0.5) * CELL))
        gap = np.hypot(spots[:, 0] - x, spots[:, 1] - y)
        k = int(np.argmin(gap))
        return (float(spots[k, 0]), float(spots[k, 1])) if gap[k] <= ROOM_WITHIN else (x, y)

    def with_robots(self, robots: np.ndarray, x: float, y: float) -> np.ndarray:
        return _add_robots(self.static, robots, x, y)

    def distances(self, x: float, y: float, cost: np.ndarray | None = None) -> np.ndarray:
        """Priced distance from every cell to a point."""
        return _dijkstra(self.static if cost is None else cost, *self.cell(x, y))

    def descend(self, dist: np.ndarray, x: float, y: float, limit: int = 400) -> np.ndarray:
        return _descend(dist, *self.cell(x, y), limit)

    def trench_at(self, x: float, y: float, margin: float) -> bool:
        return any(
            x0 - margin < x < x1 + margin and y0 < y < y1 for x0, y0, x1, y1 in self.trenches
        )
