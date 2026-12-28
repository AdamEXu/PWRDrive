"""Load a field TOML into the flat arrays the numba kernels read.

A field is one convex boundary plus convex polygon obstacles. The routing graph is built on
the obstacles grown by `route_radius`, with each grown corner chamfered once, so shortest
paths around fixed structures reduce to a lookup over precomputed node distances.

A field may also have `[[terrain]]` zones of kind "bump", convex polygons a robot drives over,
and `[[passages]]`, openings between two parallel faces narrower than the route radius allows.
Route costs are seconds at `route_mps`, written as metres at that speed, so on a field with
neither they are plain lengths. A robot that can cross bumps pays the time they cost at
`bump_mps`; one that cannot routes around them as if they were structures. A robot whose
footprint fits a passage square-on may drive through it along its lane: the band where its
centre keeps `LANE_CLEARANCE` to both faces, held square to the passage.

`[[gaps]]` are openings between a structure and an end wall, driven along y, that no route takes. A
robot in one is routed straight out of its nearer end, and only routes know of them: what a robot
senses and collides with is the same with and without.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

from pwrdrive.config.models import RobotParams
from pwrdrive.sim2d import physics

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIELD = REPO_ROOT / "assets" / "field" / "reefscape_2025.toml"
_UNITS = {"m": 1.0, "in": 0.0254}
NAV_MAX = 80
_NODE_PUSH = 0.01
_RP = RobotParams()
OUR_HALF = _RP.bumper_length / 2.0
OUR_BUMP_MPS = _RP.bump_max_mps if _RP.bump_crossable else 0.0
# Other robots cross bumps. ASSUMPTION, not measured: the speed a robot can hold over one.
OTHER_BUMP_MPS = 1.5
LANE_CLEARANCE = 0.03  # m of bumper gap to each face that a lane keeps, square-on
ROUTE_MPS = _RP.max_vel
ROUTE_ACCEL = _RP.max_accel
ZONE_KINDS = ("bump",)


class FieldArrays(NamedTuple):
    """Half-planes are (nx, ny, offset) with the solid/inside side at n.p <= offset."""

    length: float
    width: float
    solid_v: np.ndarray  # structures, then a slab behind every wall, as `sim2d.physics.Field`
    solid_h: np.ndarray
    solid_n: np.ndarray
    bump_box: np.ndarray  # (Z, 4) cx cy hx hy of the bumps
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
    nav_d: np.ndarray  # (M, M) least cost between nodes, metres at route_mps
    zone_v: np.ndarray  # (Z, V, 2) bumps, CCW, padded like poly_v
    zone_h: np.ndarray  # (Z, V, 3)
    zone_n: np.ndarray  # (Z,)
    lane: np.ndarray  # (L, 9) per passage: the band a square-on centre may use, the box between
    # the faces that holds it, both run out past the passage's ends by the last column
    bump_mps: float  # our robot's speed over a bump; 0 where it cannot cross one
    other_mps: float  # every other robot's
    route_mps: float
    route_accel: float
    nav_shut: np.ndarray  # (L, M, M) nav_d with each lane in turn closed
    gap: np.ndarray  # (G, 9) per gap: the box between the faces, the band of x a square-on centre
    # may use, its half size, and the x and the distance past either end where it is out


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


def _wall_slabs(boundary: np.ndarray) -> list[np.ndarray]:
    """A metre-thick outline outside every edge of the anticlockwise, convex playing area."""
    out = []
    for p, q in zip(boundary, np.roll(boundary, -1, 0), strict=True):
        d = (q - p) / np.linalg.norm(q - p)
        away = np.array([d[1], -d[0]])
        a, b = p - d, q + d
        out.append(np.array([a, a + away, b + away, b]))
    return out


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


def _square_gap(h: np.ndarray, p: np.ndarray, half: float) -> float:
    """Separating-axis gap between a field-aligned square and a convex polygon."""
    gap = float(np.max(h[:, :2] @ p - h[:, 2] - half * np.abs(h[:, :2]).sum(1)))
    lo, hi = h_vertices(h).min(0), h_vertices(h).max(0)
    return max(gap, lo[0] - p[0] - half, p[0] - half - hi[0], lo[1] - p[1] - half,
               p[1] - half - hi[1])  # fmt: skip


def h_vertices(h: np.ndarray) -> np.ndarray:
    return np.array([_intersect(h[i - 1], h[i]) for i in range(len(h))])


def _lanes(raw: dict, scale: float, half: float, keep: list[np.ndarray], bound: np.ndarray,
           reach: float) -> np.ndarray:  # fmt: skip
    """One row per passage the footprint fits; see `FieldArrays.lane`. The band runs `reach`
    past either end of the passage, out to where the route radius is free of its faces."""
    rows = []
    side = half + LANE_CLEARANCE
    for p in raw.get("passages", []):
        x0, y0, x1, y1 = (float(c) * scale for c in p["rect"])
        if p["axis"] == "x":
            band = (x0 - reach, y0 + side, x1 + reach, y1 - side)
            box = (x0 - reach, y0, x1 + reach, y1)
        elif p["axis"] == "y":
            band = (x0 + side, y0 - reach, x1 - side, y1 + reach)
            box = (x0, y0 - reach, x1, y1 + reach)
        else:
            raise ValueError(f"passage {p['name']}: axis must be x or y")
        if band[0] > band[2] or band[1] > band[3]:
            continue
        for bx in np.linspace(band[0], band[2], 25):
            for by in np.linspace(band[1], band[3], 3):
                q = np.array([bx, by])
                worst = min(float(np.min(bound[:, 2] - bound[:, :2] @ q - half)),
                            min((_square_gap(h, q, half) for h in keep), default=1e9))  # fmt: skip
                if worst < LANE_CLEARANCE - 1e-6:
                    raise ValueError(f"passage {p['name']}: its lane at {q} is not clear")
        rows.append((*band, *box, reach))
    return np.array(rows, float).reshape(-1, 9)


def _gaps(raw: dict, scale: float, length: float, half: float, reach: float) -> np.ndarray:
    """One row per gap; see `FieldArrays.gap`."""
    rows = []
    for g in raw.get("gaps", []):
        x0, y0, x1, y1 = (float(c) * scale for c in g["rect"])
        side = min(half + LANE_CLEARANCE, 0.5 * (x1 - x0))
        out = x0 + reach if x0 < 0.5 * length else x1 - reach
        rows.append((x0, y0, x1, y1, x0 + side, x1 - side, half, out, reach))
    return np.array(rows, float).reshape(-1, 9)


def _clip_inside(h: np.ndarray, p: np.ndarray, q: np.ndarray) -> float:
    """Length of segment p-q inside the convex polygon of half-planes `h`."""
    t0, t1 = 0.0, 1.0
    for nx, ny, off in h:
        a = nx * p[0] + ny * p[1] - off
        b = nx * q[0] + ny * q[1] - off
        if a >= 0.0 and b >= 0.0:
            return 0.0
        if a > 0.0:
            t0 = max(t0, a / (a - b))
        elif b > 0.0:
            t1 = min(t1, a / (a - b))
    return max(t1 - t0, 0.0) * float(np.hypot(*(q - p)))


def bump_extra(inside: float, speed: float, cap: float, accel: float) -> float:
    """Metres at `speed` that `inside` m over a bump at `cap` cost: the slower crossing, and
    braking down to `cap` and speeding up again."""
    if inside <= 0.0 or cap <= 0.0 or cap >= speed:
        return 0.0
    return inside * (speed / cap - 1.0) + (speed - cap) ** 2 / accel


def load_field(
    path: str | Path = DEFAULT_FIELD,
    *,
    route_radius: float = 0.70,
    extra: Sequence[np.ndarray] = (),
    half: float | None = OUR_HALF,
    bump_mps: float = OUR_BUMP_MPS,
    zones: bool = True,
    other_mps: float = OTHER_BUMP_MPS,
    gaps: bool = True,
) -> FieldMap:
    """`extra` are the vertices, in metres, of further obstacles that the file does not have.

    The routing is for a robot of footprint `half` (lanes through passages it fits; None for
    no lanes) that crosses bumps at `bump_mps`, or not at all if that is 0. `zones=False`
    leaves the file's zones out altogether, as if the field had none; `gaps=False` its gaps."""
    with Path(path).open("rb") as fh:
        raw = tomllib.load(fh)
    scale = _UNITS[raw["units"]]
    boundary = _ccw(np.asarray(raw["boundary"], float) * scale)
    bound = _half_planes(boundary)
    polys = [_obstacle_vertices(o, scale) for o in raw.get("obstacles", [])]
    polys += [_ccw(np.asarray(v, float)) for v in extra]
    names = (*(o["name"] for o in raw.get("obstacles", [])), *("extra" for _ in extra))
    zone_list = [
        _ccw(np.asarray(z["vertices"], float) * scale)
        for z in (raw.get("terrain", []) if zones else [])
        if z["kind"] in ZONE_KINDS
    ]
    closed = zone_list if bump_mps <= 0.0 else []
    routed = polys + closed

    vmax = max((len(v) for v in routed), default=1)
    pad = lambda a, n: np.concatenate((a, np.repeat(a[-1:], n - len(a), 0)))  # noqa: E731
    count = len(polys)
    poly_v = np.zeros((count, vmax, 2))
    poly_h = np.zeros((count, vmax, 3))
    grown_h = np.zeros((len(routed), 2 * vmax, 3))
    edges, normals, nodes = [], [], []
    for i in range(len(boundary)):
        edges.append((*boundary[i], *boundary[(i + 1) % len(boundary)]))
        normals.append(-bound[i, :2])
    for o, v in enumerate(routed):
        g = _grow(v, route_radius)
        grown_h[o] = pad(g, 2 * vmax)
        if o < count:
            h = _half_planes(v)
            poly_v[o], poly_h[o] = pad(v, vmax), pad(h, vmax)
            for i in range(len(v)):
                edges.append((*v[i], *v[(i + 1) % len(v)]))
                normals.append(h[i, :2])
        pushed = _grow(v, route_radius + _NODE_PUSH)
        nodes += [_intersect(pushed[i - 1], pushed[i]) for i in range(len(pushed))]

    grown = [_grow(v, route_radius) for v in routed]
    nodes = [
        p
        for p in nodes
        if np.all(bound[:, :2] @ p <= bound[:, 2] - route_radius)
        and not any(np.all(g[:, :2] @ p < g[:, 2]) for g in grown)
    ]
    keep = [_half_planes(v) for v in routed]
    lane = (
        np.zeros((0, 9))
        if half is None
        else _lanes(raw, scale, half, keep, bound, route_radius + _NODE_PUSH)
    )
    for b in lane:
        # Both sides of each end of the lane: whichever side a route comes in on leaves the
        # most room across the lane to turn into it.
        for x, y in ((b[0], b[1]), (b[0], b[3]), (b[2], b[1]), (b[2], b[3])):
            nodes.append(np.array([x, y]))
    if len(nodes) > NAV_MAX:
        raise ValueError(f"{len(nodes)} routing nodes exceed NAV_MAX={NAV_MAX}")
    nav = np.array(nodes).reshape(-1, 2)
    zone_h_list = [_half_planes(v) for v in zone_list]
    costed = zone_h_list if bump_mps > 0.0 else []
    m = len(nav)

    def least_costs(shut: int) -> np.ndarray:
        d = np.full((m, m), np.inf)
        for i in range(m):
            d[i, i] = 0.0
            for j in range(i):
                if shut >= 0 and _lane_spans(_passage(lane[shut])[None], nav[i], nav[j]):
                    continue
                if _visible(grown, lane, nav[i], nav[j]):
                    d[i, j] = d[j, i] = float(np.hypot(*(nav[i] - nav[j]))) + sum(
                        bump_extra(_clip_inside(h, nav[i], nav[j]), ROUTE_MPS, bump_mps,
                                   ROUTE_ACCEL)
                        for h in costed
                    )  # fmt: skip
        for k in range(m):
            d = np.minimum(d, d[:, k : k + 1] + d[k : k + 1, :])
        return d

    d = least_costs(-1)
    shut = np.zeros((len(lane), m, m))
    for k in range(len(lane)):
        shut[k] = least_costs(k)

    zmax = max((len(v) for v in zone_list), default=1)
    zone_v = np.zeros((len(zone_list), zmax, 2))
    zone_h = np.zeros((len(zone_list), zmax, 3))
    for z, v in enumerate(zone_list):
        zone_v[z], zone_h[z] = pad(v, zmax), pad(zone_h_list[z], zmax)

    solid = physics.solids([*polys, *_wall_slabs(boundary)])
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
            grown_n=np.array([2 * len(v) for v in routed], np.int64),
            nav=c(nav),
            nav_d=c(d),
            zone_v=zone_v,
            zone_h=zone_h,
            zone_n=np.array([len(v) for v in zone_list], np.int64),
            solid_v=solid[0],
            solid_h=solid[1],
            solid_n=solid[2],
            bump_box=np.array(
                [(*(v.min(0) + v.max(0)) / 2, *(v.max(0) - v.min(0)) / 2) for v in zone_list]
            ).reshape(-1, 4),
            lane=c(lane),
            bump_mps=float(bump_mps),
            other_mps=float(other_mps),
            route_mps=float(ROUTE_MPS),
            route_accel=float(ROUTE_ACCEL),
            nav_shut=c(shut),
            gap=c(
                _gaps(
                    raw if gaps else {},
                    scale,
                    float(boundary[:, 0].max()),
                    OUR_HALF if half is None else half,
                    route_radius + _NODE_PUSH,
                )
            ),
        ),
    )


def _passage(b: np.ndarray) -> np.ndarray:
    """A lane row whose band is its passage between the faces, as `geometry.passage_box`."""
    rx = b[8] if b[2] - b[0] >= b[3] - b[1] else 0.0
    ry = b[8] - rx
    return np.array([b[4] + rx, b[5] + ry, b[6] - rx, b[7] - ry])


def _lane_spans(lane: np.ndarray, p: np.ndarray, q: np.ndarray) -> list[tuple[float, float]]:
    out = []
    for b in lane:
        h = np.array([[-1.0, 0.0, -b[0]], [1.0, 0.0, b[2]], [0.0, -1.0, -b[1]], [0.0, 1.0, b[3]]])
        t0, t1 = 0.0, 1.0
        for nx, ny, off in h:
            a = nx * p[0] + ny * p[1] - off
            e = nx * q[0] + ny * q[1] - off
            if a > 0.0 and e > 0.0:
                t0, t1 = 1.0, 0.0
                break
            if a > 0.0:
                t0 = max(t0, a / (a - e))
            elif e > 0.0:
                t1 = min(t1, a / (a - e))
        if t0 < t1:
            out.append((t0, t1))
    return out


def _visible(grown: list[np.ndarray], lane: np.ndarray, p: np.ndarray, q: np.ndarray) -> bool:
    """`geometry.line_free` for the loader: no grown obstacle on the segment, except where it
    runs along a lane."""
    spans = _lane_spans(lane, p, q)
    for g in grown:
        t0, t1 = 0.0, 1.0
        for nx, ny, off in g:
            a = nx * p[0] + ny * p[1] - off
            b = nx * q[0] + ny * q[1] - off
            if a >= 0.0 and b >= 0.0:
                t0, t1 = 1.0, 0.0
                break
            if a > 0.0:
                t0 = max(t0, a / (a - b))
            elif b > 0.0:
                t1 = min(t1, a / (a - b))
        if t0 < t1:
            if not spans:
                return False
            at = t0
            for _ in range(len(spans)):
                for s0, s1 in spans:
                    if s0 <= at + 1e-9 and s1 > at:
                        at = s1
            if at < t1 - 1e-9:
                return False
    return True
