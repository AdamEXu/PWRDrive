"""The fixed structures as the simulator collides with them, and routes around them."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from pwrdrive.jit_cache import nb
from pwrdrive.parts import nearest_cell, parts

CELL = 0.1
HALF = 0.457  # m, half the bumper square
REACH = 0.636  # m, robot centre to the front of the deployed intake
NEED = 0.60  # m, centre clearance the smoothed path is pushed out to
STAND = 0.75  # m, centre clearance in which the robot can turn right round, intake out
FITS = 0.48  # m, centre clearance in which it can stand at all
ROOM_WITHIN = 0.5  # m a given point with less room than STAND is moved to have it
SQUARE = 0.55  # m from the centre to each side: with less it jams, and trenches have 0.57
TIGHT = 0.2  # m from room for that at which it still stops with less
NOBODY = np.zeros((0, 2))
CLOSED = 25.0  # a metre where the robot does not fit
OUTSIDE = 1  # cell kinds
STRUCTURE = 2
BUMP = 3

ARRIVES = 2.5  # m/s, how soon ours gets anywhere
AHEAD_S = 1.2  # s that another robot is taken to keep its velocity
STRAYS = 0.5  # 1/m, how fast a robot's whereabouts blur with the way it goes until then
LEAVES_S = 3.0  # s that waiting for a moving robot to clear the way would take at most
SAME_WAY = 0.6  # m to the side within which it is still the same way round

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


@nb.njit("f8[:](f8[:, :], f8[:, :])", cache=True, error_model="numpy")
def _clearances(rects, pts):
    out = np.empty(pts.shape[0])
    for k in range(pts.shape[0]):
        out[k] = clearance_at(rects, pts[k, 0], pts[k, 1])
    return out


@nb.njit("b1[:](f8[:, :], f8[:, :], f8)", cache=True)
def _in_trench(rects, pts, margin):
    out = np.zeros(pts.shape[0], np.bool_)
    for k in range(pts.shape[0]):
        x, y = pts[k]
        for r in range(rects.shape[0]):
            x0, y0, x1, y1 = rects[r]
            out[k] |= x0 - margin < x < x1 + margin and y0 < y < y1
    return out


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
                out[i, j] = CLOSED
            else:
                out[i, j] = 1.0 + 2.5 * max(0.0, (0.85 - c) / 0.37) ** 2
    return out


SHELF = 0.1  # no step costs less: both cells of one are priced at 1 or more
SHELVES = 2048  # more than the dearest step crosses


@njit
def _dijkstra(cost, gi, gj):
    """Distances on shelves of like length instead of in a heap. The order within a shelf is open,
    but no shorter way can turn up through a later one, so the result does not depend on it."""
    nx, ny = cost.shape
    w = ny + 2
    price = np.full((nx + 2) * w, np.inf)
    dist = np.full((nx + 2) * w, np.inf)
    for i in range(nx):
        for j in range(ny):
            c = cost[i, j]
            price[(i + 1) * w + j + 1] = min(c, 1e3) if np.isfinite(c) else np.inf
    shelf = np.full(SHELVES, -1, np.int32)
    pool = 8 * nx * ny + 1
    where, behind, at = np.empty(pool, np.int32), np.empty(pool, np.int32), np.empty(pool)
    straight, across = CELL * math.hypot(1, 0) * 0.5, CELL * math.hypot(1, 1) * 0.5
    start = (gi + 1) * w + gj + 1
    dist[start] = 0.0
    where[0], behind[0], at[0] = start, -1, 0.0
    shelf[0], used, waiting, now = 0, 1, 1, 0
    while waiting:
        e = shelf[now % SHELVES]
        if e < 0:
            now += 1
            continue
        shelf[now % SHELVES] = behind[e]
        waiting -= 1
        a, d = where[e], at[e]
        if d > dist[a]:
            continue
        here = price[a]
        for di in range(-1, 2):
            for dj in range(-1, 2):
                if di == 0 and dj == 0:
                    continue
                b = a + di * w + dj
                if di != 0 and dj != 0:
                    if price[a + dj] == np.inf or price[a + di * w] == np.inf:
                        continue
                    to = d + across * (here + price[b])
                else:
                    to = d + straight * (here + price[b])
                if to < dist[b]:
                    dist[b] = to
                    n = int(to / SHELF) % SHELVES
                    where[used], behind[used], at[used] = b, shelf[n], to
                    shelf[n] = used
                    used += 1
                    waiting += 1
    return dist.reshape(nx + 2, w)[1:-1, 1:-1].copy()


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
    """Price the cells around where each other robot will be when ours could get to them, the less
    the farther a moving one can go while ours gets there and waits: it is not worth a long way
    round."""
    out = cost.copy()
    nx, ny = cost.shape
    for r in range(robots.shape[0]):
        rx, ry, vx, vy = robots[r]
        speed = math.hypot(vx, vy)
        ex, ey = rx + vx * AHEAD_S, ry + vy * AHEAD_S
        i0, i1 = int((min(rx, ex) - 1.6) / CELL), int((max(rx, ex) + 1.6) / CELL)
        j0, j1 = int((min(ry, ey) - 1.6) / CELL), int((max(ry, ey) + 1.6) / CELL)
        for i in range(max(0, i0), min(nx, i1 + 1)):
            for j in range(max(0, j0), min(ny, j1 + 1)):
                cx, cy = (i + 0.5) * CELL, (j + 0.5) * CELL
                after = math.hypot(cx - x, cy - y) / ARRIVES
                t = min(after, AHEAD_S)
                d = math.hypot(cx - rx - vx * t, cy - ry - vy * t)
                if d >= 1.6:
                    continue
                strayed = STRAYS * speed * (after + LEAVES_S)
                sure = 1.0 / (1.0 + strayed * strayed)
                if d < 0.95:
                    out[i, j] += 40.0 * sure
                elif d < 1.05:
                    out[i, j] += 14.0 * sure
                else:
                    out[i, j] += 4.0 * (1.6 - d) / 0.55 * sure
    return out


@njit
def _keep_to(cost, way, more):
    """Make every cell away from the points of `way` dearer."""
    out = cost + more
    nx, ny = cost.shape
    n = int(SAME_WAY / CELL)
    for k in range(way.shape[0]):
        i, j = int(way[k, 0] / CELL), int(way[k, 1] / CELL)
        for a in range(max(0, i - n), min(nx, i + n + 1)):
            for b in range(max(0, j - n), min(ny, j + n + 1)):
                if (a - i) ** 2 + (b - j) ** 2 <= n * n:
                    out[a, b] = cost[a, b]
    return out


@njit
def _square_fits(rects, nx, ny):
    """The cells in which the robot, square to the field, stands clear."""
    out = np.ones((nx, ny), np.bool_)
    for i in range(nx):
        for j in range(ny):
            x, y = (i + 0.5) * CELL, (j + 0.5) * CELL
            for k in range(rects.shape[0]):
                x0, y0, x1, y1 = rects[k]
                out[i, j] &= max(x0 - x, x - x1, y0 - y, y - y1) >= SQUARE
    return out


@njit
def _near(cells, within):
    """The cells at most `within` metres from one of `cells`."""
    out = cells.copy()
    nx, ny = cells.shape
    n = round(within / CELL)
    for i in range(nx):
        for j in range(ny):
            if not cells[i, j]:
                continue
            for a in range(max(0, i - n), min(nx, i + n + 1)):
                for b in range(max(0, j - n), min(ny, j + n + 1)):
                    out[a, b] |= (a - i) ** 2 + (b - j) ** 2 <= n * n
    return out


ROUNDING = 1e-9  # m


def _lane(roofs, legs) -> tuple[float, float, float, float]:
    """The floor of a trench between its legs, or the leg and the wall, as long as the legs are."""
    x0, y0, _, _ = np.min(roofs, axis=0)
    _, _, x1, y1 = np.max(roofs, axis=0)
    for a, b, c, d in legs:
        x0, x1 = min(x0, a), max(x1, c)
        above = b + d > y0 + y1
        if above and b < y1 - ROUNDING:
            y1 = b
        elif not above and d > y0 + ROUNDING:
            y0 = d
    return float(x0), float(y0), float(x1), float(y1)


class FieldMap:
    def __init__(self, model: mujoco.MjModel):
        """Read from the compiled model, not the field file: the bump colliders are longer than
        the bumps drawn, and it is the colliders the robot meets."""
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        solid, bumps, self.roofs = [], [], []
        spans, legs, posts = {}, {}, {}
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
                if "_upright_" in name:
                    posts.setdefault(name.split("_upright_")[0], []).append(rect)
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
        self.trench_rects = np.array(self.trenches, float).reshape(-1, 4)
        self.near = clearance_grid(self.rects, self.length, self.width)
        self.nx, self.ny = math.ceil(self.length / CELL), math.ceil(self.width / CELL)
        self.clear, self.kind = _grids(self.rects, self.n_solid, self.nx, self.ny)
        self.static = _static_cost(self.clear, self.kind)
        # Between a tower's posts and the wall a robot fits, but it cannot turn there, and its shots
        # hit the rungs.
        self.behind_posts = []
        for pair in posts.values():
            (x0, y0), (x1, y1) = np.min(pair, axis=0)[:2], np.max(pair, axis=0)[2:]
            low = x0 < self.length / 2.0
            self.behind_posts.append((0.0, y0, x1, y1) if low else (x0, y0, self.length, y1))
            i = slice(0, int(x1 / CELL)) if low else slice(int(x0 / CELL) + 1, None)
            j = slice(int(y0 / CELL), int(y1 / CELL) + 1)
            self.static[i, j] = np.maximum(self.static[i, j], CLOSED)
        self.roomy = self.clear >= STAND
        free, passable = self.clear >= FITS, self.kind != STRUCTURE
        part = parts(free, passable)
        # Clearance is a circle's, so it also finds room between posts closer than the bumpers.
        self.pocket = ~np.isin(part, part[self.roomy])
        self.part = parts(free & ~self.pocket, passable)
        lane = free & _square_fits(self.rects, self.nx, self.ny)
        self.stands = (self.roomy | (lane & ~_near(self.roomy, ROOM_WITHIN))) & ~self.pocket
        self.leaves = _near(lane, TIGHT) & ~self.pocket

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

    def solid_clearances(self, pts: np.ndarray) -> np.ndarray:
        return _clearances(self.solid, pts)

    def _part(self, x: float, y: float) -> int:
        return int(self.part[self.cell(x, y)])

    def can_get_to(self, at: tuple[float, float], start: tuple[float, float]) -> bool:
        """Whether a robot at `start` can get to a point and stand there."""
        if self.clearance(*at) < FITS or not self.leaves[self.cell(*at)]:
            return False
        return self._part(*at) == self._part(*start)

    def make_room(
        self, x: float, y: float, start: tuple[float, float], turning: bool = False
    ) -> tuple[float, float]:
        """The nearest point that a robot at `start` can get to, with room to stand turned any way
        if there is some near or it is to be `turning` there."""
        room = self.clearance(x, y)
        if room >= STAND and self.can_get_to((x, y), start):
            return x, y
        spot = self.nearest_room(x, y, start, True)
        if turning or math.dist(spot, (x, y)) <= ROOM_WITHIN:
            return spot
        if self.can_get_to((x, y), start):
            return x, y
        return self.nearest_room(x, y, start, False)

    def nearest_room(
        self,
        x: float,
        y: float,
        start: tuple[float, float],
        turning: bool,
        robots: np.ndarray = NOBODY,
        apart: float = 0.0,
    ) -> tuple[float, float]:
        """The middle of the nearest cell to stand in, `apart` from the middles of `robots`."""
        spots = self.roomy if turning else self.stands
        here = spots & (self.part == self._part(*start))
        i, j = nearest_cell(here if here.any() else spots, CELL, x, y, *start,
                            np.ascontiguousarray(robots), apart)  # fmt: skip
        return (float(i + 0.5) * CELL, float(j + 0.5) * CELL) if i >= 0 else (x, y)

    def with_robots(self, robots: np.ndarray, x: float, y: float) -> np.ndarray:
        return _add_robots(self.static, np.ascontiguousarray(robots), x, y)

    def keep_to(self, way: np.ndarray, cost: np.ndarray, more: float) -> np.ndarray:
        """`cost` with which `way`, the points of a path, stays the way to go unless another is
        clearly shorter: a metre of any other is priced `more` higher."""
        return _keep_to(cost, way, more)

    def distances(self, x: float, y: float, cost: np.ndarray | None = None) -> np.ndarray:
        """Priced distance from every cell to a point."""
        return _dijkstra(self.static if cost is None else cost, *self.cell(x, y))

    def descend(self, dist: np.ndarray, x: float, y: float, limit: int = 400) -> np.ndarray:
        return _descend(dist, *self.cell(x, y), limit)

    def trench_at(self, x: float, y: float, margin: float) -> bool:
        return any(
            x0 - margin < x < x1 + margin and y0 < y < y1 for x0, y0, x1, y1 in self.trenches
        )

    def in_trench(self, pts: np.ndarray, margin: float) -> np.ndarray:
        """`trench_at` for every point."""
        return _in_trench(self.trench_rects, pts, margin)
