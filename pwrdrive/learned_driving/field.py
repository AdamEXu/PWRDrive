"""Load a field TOML into the flat arrays the numba kernels read.

A field is one convex boundary plus convex polygon obstacles. The routing graph is built on
the obstacles grown by `route_radius`, with each grown corner chamfered once, so shortest
paths around fixed structures reduce to a lookup over precomputed node distances.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIELD = REPO_ROOT / "assets" / "field" / "reefscape_2025.toml"
_UNITS = {"m": 1.0, "in": 0.0254}
NAV_MAX = 64
_NODE_PUSH = 0.01
ROUTE_RADIUS = 0.70


class FieldArrays(NamedTuple):
    """Half-planes are (nx, ny, offset) with the solid/inside side at n.p <= offset."""

    length: float
    width: float
    bound: np.ndarray  # (B, 3) playing area is n.p <= offset
    poly_v: np.ndarray  # (O, V, 2) CCW vertices, padded by repeating the last
    poly_h: np.ndarray  # (O, V, 3) outward half-planes, padded likewise
    poly_n: np.ndarray  # (O,) vertex counts
    edges: np.ndarray  # (E, 4) every wall and obstacle edge, x0 y0 x1 y1
    edge_n: np.ndarray  # (E, 2) unit normal into free space
    route_radius: float
    grown_h: np.ndarray  # (O, H, 3) grown, chamfered obstacles
    grown_n: np.ndarray  # (O,)
    nav: np.ndarray  # (M, 2) routing nodes
    nav_d: np.ndarray  # (M, M) shortest distance between nodes


@dataclass(frozen=True, slots=True)
class FieldMap:
    name: str
    obstacle_names: tuple[str, ...]
    arrays: FieldArrays


def _ccw(v: np.ndarray) -> np.ndarray:
    x, y = v[:, 0], v[:, 1]
    area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return v if area > 0 else v[::-1]


def _half_planes(v: np.ndarray) -> np.ndarray:
    """Outward half-planes of a CCW convex polygon, one per edge v[i] -> v[i+1]."""
    e = np.roll(v, -1, axis=0) - v
    n = np.stack((e[:, 1], -e[:, 0]), -1) / np.linalg.norm(e, axis=1, keepdims=True)
    h = np.column_stack((n, (n * v).sum(1)))
    if np.any(v @ n.T > h[:, 2] + 1e-6):
        raise ValueError("field polygons must be convex")
    return h


def _intersect(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.solve(np.stack((a[:2], b[:2])), np.array([a[2], b[2]]))


def _grow(v: np.ndarray, r: float) -> np.ndarray:
    """Half-planes of the polygon grown by r, with one chamfer tangent to each corner arc."""
    h = _half_planes(v)
    out = []
    for i in range(len(v)):
        n = h[i - 1, :2] + h[i, :2]
        n /= np.linalg.norm(n)
        out.append((*n, float(n @ v[i]) + r))
        out.append((h[i, 0], h[i, 1], h[i, 2] + r))
    return np.array(out)


def _obstacle_vertices(o: dict, scale: float) -> np.ndarray:
    if "regular" in o:
        g = o["regular"]
        k = int(g["sides"])
        circum = float(g["across_flats"]) / 2.0 / math.cos(math.pi / k)
        a = math.radians(float(g["face_angle_deg"])) + (np.arange(k) + 0.5) * 2.0 * math.pi / k
        v = np.asarray(g["center"], float) + circum * np.stack((np.cos(a), np.sin(a)), -1)
    else:
        v = np.asarray(o["vertices"], float)
    return _ccw(v * scale)


def segment_hits(h: np.ndarray, p: np.ndarray, q: np.ndarray) -> bool:
    t0, t1 = 0.0, 1.0
    for nx, ny, off in h:
        a = nx * p[0] + ny * p[1] - off
        b = nx * q[0] + ny * q[1] - off
        if a >= 0.0 and b >= 0.0:
            return False
        if a > 0.0:
            t0 = max(t0, a / (a - b))
        elif b > 0.0:
            t1 = min(t1, a / (a - b))
    return t0 < t1


def load_field(
    path: str | Path = DEFAULT_FIELD,
    *,
    route_radius: float | None = None,
    extra: Sequence[np.ndarray] = (),
) -> FieldMap:
    """`extra` are the vertices, in metres, of further obstacles that the file does not have.
    `route_radius` defaults to the file's, else ROUTE_RADIUS."""
    with Path(path).open("rb") as fh:
        raw = tomllib.load(fh)
    if route_radius is None:
        route_radius = float(raw.get("route_radius", ROUTE_RADIUS))
    scale = _UNITS[raw["units"]]
    boundary = _ccw(np.asarray(raw["boundary"], float) * scale)
    bound = _half_planes(boundary)
    polys = [_obstacle_vertices(o, scale) for o in raw.get("obstacles", [])]
    polys += [_ccw(np.asarray(v, float)) for v in extra]
    names = (*(o["name"] for o in raw.get("obstacles", [])), *("extra" for _ in extra))

    vmax = max((len(v) for v in polys), default=1)
    pad = lambda a, n: np.concatenate((a, np.repeat(a[-1:], n - len(a), 0)))  # noqa: E731
    count = len(polys)
    poly_v = np.zeros((count, vmax, 2))
    poly_h = np.zeros((count, vmax, 3))
    grown_h = np.zeros((count, 2 * vmax, 3))
    edges, normals, nodes = [], [], []
    for i in range(len(boundary)):
        edges.append((*boundary[i], *boundary[(i + 1) % len(boundary)]))
        normals.append(-bound[i, :2])
    for o, v in enumerate(polys):
        h, g = _half_planes(v), _grow(v, route_radius)
        poly_v[o], poly_h[o], grown_h[o] = pad(v, vmax), pad(h, vmax), pad(g, 2 * vmax)
        for i in range(len(v)):
            edges.append((*v[i], *v[(i + 1) % len(v)]))
            normals.append(h[i, :2])
        pushed = _grow(v, route_radius + _NODE_PUSH)
        nodes += [_intersect(pushed[i - 1], pushed[i]) for i in range(len(pushed))]

    grown = [_grow(v, route_radius) for v in polys]
    nodes = [
        p
        for p in nodes
        if np.all(bound[:, :2] @ p <= bound[:, 2] - route_radius)
        and not any(np.all(g[:, :2] @ p < g[:, 2]) for g in grown)
    ]
    if len(nodes) > NAV_MAX:
        raise ValueError(f"{len(nodes)} routing nodes exceed NAV_MAX={NAV_MAX}")
    nav = np.array(nodes).reshape(-1, 2)
    m = len(nav)
    d = np.full((m, m), np.inf)
    for i in range(m):
        d[i, i] = 0.0
        for j in range(i):
            if not any(segment_hits(g, nav[i], nav[j]) for g in grown):
                d[i, j] = d[j, i] = float(np.hypot(*(nav[i] - nav[j])))
    for k in range(m):
        d = np.minimum(d, d[:, k : k + 1] + d[k : k + 1, :])

    c = np.ascontiguousarray
    return FieldMap(
        name=raw["name"],
        obstacle_names=names,
        arrays=FieldArrays(
            length=float(boundary[:, 0].max()),
            width=float(boundary[:, 1].max()),
            bound=c(bound),
            poly_v=poly_v,
            poly_h=poly_h,
            poly_n=np.array([len(v) for v in polys], np.int64),
            edges=np.array(edges),
            edge_n=np.array(normals),
            route_radius=float(route_radius),
            grown_h=grown_h,
            grown_n=np.array([2 * len(v) for v in polys], np.int64),
            nav=c(nav),
            nav_d=c(d),
        ),
    )
