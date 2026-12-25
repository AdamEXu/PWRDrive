"""The field as the other drivers know it, seen from the alliance wall of whoever looks: their hub
is always at small x. The 2026 field turned half round is the same field, so one map serves both."""

from __future__ import annotations

import functools
import math
from collections import namedtuple

import numpy as np

from pwrdrive.core.ballistics import LAUNCH_ELEVATION
from pwrdrive.core.fuel import FuelState
from pwrdrive.core.match import FULL_MATCH_DURATION
from pwrdrive.core.model import load_field, trench_legs
from pwrdrive.fsd.shifts import FIRST, GRACE, SHIFT, SHIFTS
from pwrdrive.jit_cache import nb

njit = nb.njit(cache=True, error_model="numpy")

FINE = 0.1  # m, cells of the clearance map
CELL = 0.2  # m, cells the ways are planned on
GOAL = 0.4  # m, cells a way can end in
TIGHT = 0.47  # m from a structure to the centre of a robot that stands square to it
BUMPS, TRENCHES = 0, 1  # which of the two ways past the hubs a driver likes better
LIKED, DISLIKED = 1.3, 3.0  # price of a metre over it

Map = namedtuple(
    "Map",
    "length width hub zone tower passage near off way lying ball_r launch rise tan muzzle_r "
    "first shift shifts end grace",
)


@njit
def _clearance(rects, length, width, nx, ny):
    near, off = np.empty((nx, ny)), np.empty((nx, ny, 2))
    for i in range(nx):
        for j in range(ny):
            x, y = i * FINE, j * FINE
            best, ox, oy = x, 1.0, 0.0
            for d, a, b in ((length - x, -1.0, 0.0), (y, 0.0, 1.0), (width - y, 0.0, -1.0)):
                if d < best:
                    best, ox, oy = d, a, b
            for k in range(rects.shape[0]):
                x0, y0, x1, y1 = rects[k]
                dx, dy = x - min(max(x, x0), x1), y - min(max(y, y0), y1)
                d = math.hypot(dx, dy)
                if d < best:
                    best, ox, oy = d, dx / max(d, 1e-9), dy / max(d, 1e-9)
            near[i, j], off[i, j, 0], off[i, j, 1] = best, ox, oy
    return near, off


@njit
def _price(near, passage, liked, nx, ny):
    out = np.empty((nx, ny))
    for i in range(nx):
        for j in range(ny):
            x, y = (i + 0.5) * CELL, (j + 0.5) * CELL
            c = near[int(round(x / FINE)), int(round(y / FINE))]
            out[i, j] = 1.0 + 3.0 * max(0.0, 0.85 - c) + (30.0 if c < TIGHT else 0.0)
            if c <= 0.0:
                out[i, j] = np.inf
            for k in range(passage.shape[0]):
                x0, y0, x1, y1, kind = passage[k]
                if x0 < x < x1 and y0 < y < y1:
                    out[i, j] *= LIKED if kind == liked else DISLIKED
    return out


@njit
def _ways(price, gx, gy):
    """For every goal cell, the neighbour each cell goes to next; -1 at the goal."""
    nx, ny = price.shape
    out = np.full((gx, gy, nx, ny), -1, np.int8)
    dist, queue = np.empty((nx, ny)), np.empty((nx * ny * 40, 2), np.int64)
    per = round(GOAL / CELL)
    for a in range(gx):
        for b in range(gy):
            dist[:] = np.inf
            head = tail = 0
            for i in range(a * per, min((a + 1) * per, nx)):
                for j in range(b * per, min((b + 1) * per, ny)):
                    if np.isfinite(price[i, j]):
                        dist[i, j] = 0.0
                        queue[tail] = i, j
                        tail += 1
            while head < tail:
                i, j = queue[head]
                head += 1
                for d in range(8):
                    u, v = i + STEP[d][0], j + STEP[d][1]
                    if not (0 <= u < nx and 0 <= v < ny and np.isfinite(price[u, v])):
                        continue
                    far = CELL * math.hypot(STEP[d][0], STEP[d][1])
                    to = dist[i, j] + far * 0.5 * (price[i, j] + price[u, v])
                    if to < dist[u, v] - 1e-9:
                        dist[u, v] = to
                        out[a, b, u, v] = d ^ 4
                        if tail < queue.shape[0]:
                            queue[tail] = u, v
                            tail += 1
    return out


STEP = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))


@functools.lru_cache(maxsize=4)
def _shape(path):
    f = load_field(path)
    rects = []
    for kind in ("hubs", "towers", "outposts"):
        for e in f.raw.get(kind, []):
            (x, y), (hx, hy, _) = e["center"], e["half"]
            rects.append((x - hx, y - hy, x + hx, y + hy))
    passage = []
    for t in f.raw.get("trenches", []):
        for _, x, y, hx, hy in trench_legs(t):
            rects.append((x - hx, y - hy, x + hx, y + hy))
        (x, y), hx, hy = t["center"], t["depth_x"] / 2.0, t["clear_span"] / 2.0
        passage.append((x - hx, y - hy, x + hx, y + hy, TRENCHES))
    for b in f.raw.get("bumps", []):
        (x, y), hx, hy = b["center"], b["depth_x"] / 2.0 + 0.1, b["width_y"] / 2.0
        passage.append((x - hx, y - hy, x + hx, y + hy, BUMPS))
    rects = np.array(rects, float).reshape(-1, 4)
    passage = np.array(passage, float).reshape(-1, 5)
    near, off = _clearance(rects, f.length, f.width, round(f.length / FINE) + 2,
                           round(f.width / FINE) + 2)  # fmt: skip
    nx, ny = int(f.length / CELL), int(f.width / CELL)
    per = round(GOAL / CELL)
    way = np.stack([
        _ways(_price(near, passage, liked, nx, ny), -(-nx // per), -(-ny // per))
        for liked in (BUMPS, TRENCHES)
    ])  # fmt: skip
    return f, passage, near, off, way


def field_map(config, lying: int = int(FuelState.IN_PLAY)) -> Map:
    """`lying`: the number the simulator gives a ball that is loose on the field."""
    f, passage, near, off, way = _shape(config.field_file)
    s = config.shooting
    tower = next(t for t in f.raw["towers"] if t["alliance"] == "blue")
    return Map(
        length=float(f.length), width=float(f.width),
        hub=np.array(f.hub("blue")["center"], float), zone=float(f.alliance_zone("blue")[2]),
        tower=np.array([*tower["center"], *tower["half"][:2]], float),
        passage=passage, near=near, off=off, way=way, lying=lying,
        ball_r=config.fuel.diameter / 2.0, launch=np.array(s.turret_offset, float),
        rise=float(s.hub_opening_z), tan=math.tan(LAUNCH_ELEVATION),
        muzzle_r=float(s.muzzle_radius), first=FIRST, shift=SHIFT, shifts=SHIFTS,
        end=float(FULL_MATCH_DURATION), grace=GRACE,
    )  # fmt: skip
