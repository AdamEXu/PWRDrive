"""Bumper recognition in plan view: which robots a camera frame shows, where, and how surely.

Every robot is its bumper perimeter: a rectangle with a cover value along each side. Each camera
sees the perimeter cells that face it, lie in its field of view and have a free line of sight.
What it reports follows from those cells alone: the more bumper pixels, the likelier and the
sharper the detection; the centre is guessed from the visible span, so a hidden end moves it.

Plain arrays in, plain arrays out; no simulator, renderer or global state. All randomness comes
in as ``noise``. Entry points:

    load_table(csv, split=None)       real bumper descriptions -> ``Table``
    see(...)                          W worlds x C cameras x N robots -> ``out[W, C, N, FIELDS]``
    see_world(...)                    the same for one world, callable from numba code

Bumper table, one CSV row per span and at least one row per robot (span columns empty for a
complete, unobstructed ring):

    robot, length_m, width_m    name and outer bumper size, length along the robot's x
    side                        front, left, rear or right
    from_m, to_m                the span along that side, 0 at its middle, counter-clockwise seen
                                from above (so the front side runs from right to left)
    cover                       share of the bumper's height that cannot be seen there: 1 for a gap
                                or something solid in front, less for an open frame
    split                       train or held_out, for ``load_table``; may be missing
    season, bottom_m, top_m, profile, what, source      for the reader: every bumper is modelled
                                level and in the BUMPER ZONE, also the raised ones
"""

from __future__ import annotations

import csv
import math
from enum import IntEnum
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from pwrdrive.jit_cache import nb

SIDES = ("front", "left", "rear", "right")
CELLS = 16  # per side
BAND_TOP, BAND = 0.14605, 0.0825  # m, the BUMPER ZONE's top and height
KAPPA = 4.0 / math.pi  # mean apparent width of a square of side 1 over all aspects
ABSENT = -1


class Out(IntEnum):
    SEEN = 0  # 1 where the detector reports the robot
    P = 1  # chance that it does
    X = 2
    Y = 3
    LOS = 4  # rad, line of sight in the field frame: the axis of the two ALONG sigmas
    RANGE = 5
    ALONG = 6  # m, 1 sigma along the line of sight
    CROSS = 7
    ALONG_SLOW = 8  # the part of it that stays from frame to frame
    CROSS_SLOW = 9
    HEADING = 10  # rad in [0, PERIOD), nan if no edge is long enough
    HEADING_SIGMA = 11
    PERIOD = 12  # rad: the heading is known up to multiples of this
    ALLIANCE = 13  # 0 unread, 1 red, 2 blue
    VISIBLE = 14  # share of the bumper pixels an unobstructed view would show
    PIXELS = 15


class Noise(IntEnum):
    DETECT = 0  # uniform
    COLOUR = 1  # uniform
    RANGE = 2  # standard normal, new every frame
    BEARING = 3
    HEADING = 4
    RANGE_SLOW = 5  # standard normal, correlated over frames
    BEARING_SLOW = 6


FIELDS, NOISES = len(Out), len(Noise)


class Params(NamedTuple):
    """The detector; defaults and reasons are in ``config.models.RobotSightConfig``."""

    max_range: float
    p_max: float
    half_strength_px: float
    min_width_px: float
    row_sigma_px: float
    column_sigma_px: float
    pitch_sigma: float
    pose_sigma: float
    bearing_sigma: float
    side: float
    side_sigma: float
    hidden_gain: float
    time_sigma: float
    heading_min_m: float
    heading_max_sigma: float
    heading_floor: float
    feature_px: float
    colour_px: float
    p_colour: float
    worn_strength: float
    worn_colour: float
    cut_gain: float


def params(config: Any) -> Params:
    return Params(*(float(getattr(config, name)) for name in Params._fields))


class Table(NamedTuple):
    names: tuple[str, ...]
    size: np.ndarray  # (T, 2) length, width
    cover: np.ndarray  # (T, 4, CELLS)
    period: np.ndarray  # (T,) rad, the turn after which the description repeats


def _period(size: np.ndarray, cover: np.ndarray) -> float:
    half = np.allclose(cover, np.roll(cover, 2, axis=0))
    quarter = math.isclose(size[0], size[1]) and np.allclose(cover, np.roll(cover, 1, axis=0))
    return math.pi / 2 if quarter else math.pi if half else 2 * math.pi


def load_table(path: str | Path, split: str | None = None) -> Table:
    sizes: dict[str, tuple[float, float]] = {}
    covers: dict[str, np.ndarray] = {}
    with Path(path).open(newline="") as fh:
        for row in csv.DictReader(fh):
            if split is not None and row["split"] != split:
                continue
            name = row["robot"]
            size = float(row["length_m"]), float(row["width_m"])
            if sizes.setdefault(name, size) != size:
                raise ValueError(f"{path}: {name} has two sizes")
            cover = covers.setdefault(name, np.zeros((4, CELLS)))
            if not row["side"]:
                continue
            side = SIDES.index(row["side"])
            lo, hi, share = float(row["from_m"]), float(row["to_m"]), float(row["cover"])
            if not (lo < hi and 0.0 <= share <= 1.0):
                raise ValueError(f"{path}: {name}: bad span {lo} to {hi}, cover {share}")
            edge = np.linspace(-0.5, 0.5, CELLS + 1) * size[1 - side % 2]
            inside = np.minimum(edge[1:], hi) - np.maximum(edge[:-1], lo)
            part = np.clip(inside / np.diff(edge), 0.0, 1.0) * share
            cover[side] = 1.0 - (1.0 - cover[side]) * (1.0 - part)
    if not sizes:
        raise ValueError(f"{path}: no robots" + (f" in split {split}" if split else ""))
    size, cover = np.array(list(sizes.values())), np.array(list(covers.values()))
    period = np.array([_period(s, k) for s, k in zip(size, cover, strict=True)])
    return Table(tuple(sizes), size, cover, period)


def box_outline(cx: float, cy: float, hx: float, hy: float, top: float) -> np.ndarray:
    """The four edges of an axis-aligned box as ``outline`` rows."""
    x = np.array([cx - hx, cx + hx, cx + hx, cx - hx])
    y = np.array([cy - hy, cy - hy, cy + hy, cy + hy])
    return np.column_stack([x, y, np.roll(x, -1), np.roll(y, -1), np.full(4, top)])


njit = nb.njit(cache=True, error_model="numpy")


@njit
def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


@njit
def _crosses(cx, cy, px, py, ax, ay, bx, by):
    """How far along c -> p the segment a -> b is crossed, 0 to 1, or 2 if it is not."""
    dx, dy, ex, ey = px - cx, py - cy, bx - ax, by - ay
    den = dx * ey - dy * ex
    if den == 0.0:
        return 2.0
    wx, wy = ax - cx, ay - cy
    t = (wx * ey - wy * ex) / den
    u = (wx * dy - wy * dx) / den
    return t if 1e-6 < t < 1.0 - 1e-6 and 0.0 <= u <= 1.0 else 2.0


@njit
def _corners(x, y, yaw, length, width, out):
    c, s = math.cos(yaw), math.sin(yaw)
    for k in range(4):
        u = length / 2 if k in (0, 3) else -length / 2
        v = width / 2 if k < 2 else -width / 2
        out[k, 0], out[k, 1] = x + c * u - s * v, y + s * u + c * v


@njit
def _hidden(cx, cy, cz, px, py, r, outline, corners, solid, own):
    for e in range(outline.shape[0]):
        t = _crosses(cx, cy, px, py, outline[e, 0], outline[e, 1], outline[e, 2], outline[e, 3])
        if t <= 1.0 and cz + t * (BAND_TOP - BAND / 2 - cz) < outline[e, 4]:
            return True
    for q in range(corners.shape[0]):
        if q == r or not solid[q]:
            continue
        for k in range(4):
            a, b = corners[q, k], corners[q, (k + 1) % 4]
            if _crosses(cx, cy, px, py, a[0], a[1], b[0], b[1]) <= 1.0:
                return True
    for e in range(own.shape[0]):
        if _crosses(cx, cy, px, py, own[e, 0], own[e, 1], own[e, 2], own[e, 3]) <= 1.0:
            return True
    return False


@njit
def _behind(end, reach, los, turn, wide, side, way):
    """The centre of a robot of which one end is in view, along and across the line of sight `los`:
    `end` and `reach` are that end's bearing and range, `way` the side of the centre it is on, and
    `turn` the robot's heading from the line of sight, if it is known."""
    along, across = reach * math.cos(end - los), reach * math.sin(end - los)
    if math.isnan(turn):
        return along, across - way * wide / 2
    half, deep, far, best = side / math.sqrt(2.0), 0.0, 0.0, 0.0
    for k in range(4):
        a = turn + (k + 0.5) * math.pi / 2
        seen = way * math.sin(a) / (reach + half * (1.0 + math.cos(a)))
        if seen > best:
            deep, far, best = math.cos(a), way * math.sin(a), seen
    return along - half * deep, across - way * half * far


@njit
def _detect(p, cam, cx, cy, axis, ego_vel, robot, vel, kind, wear, red_blue, r, table_size,
            table_cover, table_period, outline, corners, solid, own, noise, out):  # fmt: skip
    out[:] = 0.0
    out[Out.HEADING] = np.nan
    length, width = table_size[kind, 0], table_size[kind, 1]
    reach = math.hypot(length, width) / 2
    dx, dy = robot[0] - cx, robot[1] - cy
    centre = math.hypot(dx, dy)
    if centre > p.max_range + reach or centre < 1e-6:
        return
    half, focal, cz = cam[4] / 2, cam[6], cam[2]
    off = _wrap(math.atan2(dy, dx) - axis)
    if centre > reach and abs(off) > half + math.asin(reach / centre):
        return
    drop = cz - BAND_TOP
    lowest = (cz - BAND_TOP + BAND / 2) / math.tan(cam[5] / 2)

    area = columns = full = feature = 0.0
    lo, hi, near = np.inf, -np.inf, np.inf
    lo_range = hi_range = widest = 0.0
    first = second = 0.0  # visible bumper on the best two sides, m
    past_lo = past_hi = False  # it goes on beyond the edge of the view
    dark_lo, dark_hi = np.inf, -np.inf  # bearings of what is hidden inside the view
    for k in range(4):
        a = robot[2] + k * math.pi / 2
        nx, ny = math.cos(a), math.sin(a)
        depth, side = (length / 2, width) if k % 2 == 0 else (width / 2, length)
        mx, my = robot[0] + nx * depth, robot[1] + ny * depth
        if (mx - cx) * nx + (my - cy) * ny >= 0.0:
            continue
        cell, shown = side / CELLS, 0.0
        for j in range(CELLS):
            s = (j + 0.5) * cell - side / 2
            px, py = mx - ny * s, my + nx * s
            rx, ry = px - cx, py - cy
            d = math.hypot(rx, ry)
            px_wide = focal * cell * abs(rx * nx + ry * ny) / (d * d)
            px_high = focal * BAND / d
            full += px_wide * px_high
            b = _wrap(math.atan2(ry, rx) - axis)
            if abs(b) > half:
                past_lo |= b < 0.0
                past_hi |= b > 0.0
                continue
            if (
                d < lowest
                or d > p.max_range
                or _hidden(cx, cy, cz, px, py, r, outline, corners, solid, own)
            ):
                dark_lo, dark_hi = min(dark_lo, b), max(dark_hi, b)
                continue
            open_ = 1.0 - table_cover[kind, k, j]
            if open_ < 0.9:
                feature += px_wide
            if open_ <= 0.0:
                continue
            area += px_wide * px_high * open_
            columns += px_wide * open_
            shown += cell * open_
            if open_ > 0.3:
                w = px_wide / focal / 2
                near = min(near, d)
                if b - w < lo:
                    lo, lo_range = b - w, d
                if b + w > hi:
                    hi, hi_range = b + w, d
                widest = max(widest, 2.0 * w)
        if shown > first:
            first, second = shown, first
        elif shown > second:
            second = shown
    if columns < p.min_width_px or hi <= lo:
        return

    out[Out.PIXELS] = area
    out[Out.VISIBLE] = area / full
    strength = area * (1.0 - p.worn_strength * wear)
    chance = p.p_max / (1.0 + (p.half_strength_px / strength) ** 2)
    out[Out.P] = chance

    los = axis + (lo + hi) / 2
    one_row = near * near * p.row_sigma_px / (focal * drop)  # range error of one image column
    edge = math.sqrt(12.0) * one_row / math.sqrt(columns)
    turn = edge / max(first, 1e-3)
    if second > 0.15:
        turn = 1.0 / math.hypot(1.0 / turn, second / edge)
    turn = math.hypot(turn, p.heading_floor)
    edge_seen = first >= p.heading_min_m and turn <= p.heading_max_sigma
    heading = robot[2] + turn * noise[Noise.HEADING]
    aspect = abs(math.cos(heading - los)) + abs(math.sin(heading - los)) if edge_seen else KAPPA
    expected = p.side * aspect
    seen_width = (lo_range + hi_range) * math.sin((hi - lo) / 2)
    missing = max(0.0, expected - seen_width)

    vx, vy = vel[0] - ego_vel[0], vel[1] - ego_vel[1]
    ux, uy = math.cos(los), math.sin(los)
    reported = near + expected / 2
    by_edge = near * near / drop * p.pitch_sigma
    by_width = reported * math.hypot(p.side_sigma / p.side, missing / expected)
    ranged = 1.0 / math.hypot(1.0 / by_edge, 1.0 / by_width)
    along_new = math.hypot(
        min(one_row / math.sqrt(columns), ranged), p.time_sigma * (vx * ux + vy * uy)
    )
    cross_new = math.hypot(
        reported * p.column_sigma_px / focal,
        p.time_sigma * (-vx * uy + vy * ux - ego_vel[2] * reported),
    )
    along_drawn = math.hypot(ranged, p.pose_sigma)
    cross_drawn = math.hypot(reported * p.bearing_sigma, p.pose_sigma)
    size = p.side_sigma / 2
    guess, step, back = p.hidden_gain * missing, 0.0, 0.0
    deep = 0.5 * guess
    if p.cut_gain > 0.0:
        cut_lo = past_lo and lo < widest - half and dark_hi < hi
        cut_hi = past_hi and hi > half - widest and dark_lo > lo
        if cut_lo != cut_hi:
            back, step = _behind(
                lo if cut_hi else hi, lo_range if cut_hi else hi_range, (lo + hi) / 2,
                heading - los if edge_seen else np.nan, expected, p.side, -1.0 if cut_hi else 1.0,
            )  # fmt: skip
            guess *= p.cut_gain
    if not edge_seen:
        size = math.hypot(size, 0.12 * p.side / 2)
    along_slow = math.sqrt(along_drawn**2 + size**2 + deep**2)
    cross_slow = math.sqrt(cross_drawn**2 + guess**2)

    if step != 0.0 and edge_seen:
        reported = back
    reported += along_drawn * noise[Noise.RANGE_SLOW] + along_new * noise[Noise.RANGE]
    side_step = step + cross_drawn * noise[Noise.BEARING_SLOW] + cross_new * noise[Noise.BEARING]
    out[Out.X] = cx + ux * reported - uy * side_step
    out[Out.Y] = cy + uy * reported + ux * side_step
    out[Out.LOS] = los
    out[Out.RANGE] = near
    out[Out.ALONG] = math.hypot(along_slow, along_new)
    out[Out.CROSS] = math.hypot(cross_slow, cross_new)
    out[Out.ALONG_SLOW], out[Out.CROSS_SLOW] = along_slow, cross_slow
    if edge_seen:
        square = abs(length - width) < 2 * p.side_sigma
        period = math.pi if second > 0.15 and not square else math.pi / 2
        if feature >= p.feature_px:
            period = max(period, table_period[kind])
        out[Out.PERIOD] = period
        out[Out.HEADING] = heading % period
        out[Out.HEADING_SIGMA] = turn
    if strength * (1.0 - p.worn_colour * wear) >= p.colour_px:
        right = noise[Noise.COLOUR] < p.p_colour
        out[Out.ALLIANCE] = red_blue if right else 3 - red_blue
    out[Out.SEEN] = 1.0 if noise[Noise.DETECT] < chance else 0.0


@njit
def see_world(p, cams, ego, ego_vel, robots, robot_vel, kind, solid, wear, alliance, table_size,
              table_cover, table_period, outline, own, noise, out):  # fmt: skip
    """One world: the arguments of ``see`` without the world axis; writes ``out[C, N, FIELDS]``."""
    n = robots.shape[0]
    corners = np.empty((n, 4, 2))
    blocks = np.zeros(n, np.bool_)
    for r in range(n):
        if kind[r] >= 0:
            size = table_size[kind[r]]
            _corners(robots[r, 0], robots[r, 1], robots[r, 2], size[0], size[1], corners[r])
            blocks[r] = solid[r]
    c, s = math.cos(ego[2]), math.sin(ego[2])
    placed = np.empty((own.shape[0], 4))
    for e in range(own.shape[0]):
        for k in (0, 2):
            placed[e, k] = ego[0] + c * own[e, k] - s * own[e, k + 1]
            placed[e, k + 1] = ego[1] + s * own[e, k] + c * own[e, k + 1]
    for i in range(cams.shape[0]):
        cam = cams[i]
        cx, cy = ego[0] + c * cam[0] - s * cam[1], ego[1] + s * cam[0] + c * cam[1]
        for r in range(n):
            if kind[r] < 0:
                out[i, r] = 0.0
                continue
            _detect(p, cam, cx, cy, ego[2] + cam[3], ego_vel, robots[r], robot_vel[r], kind[r],
                    wear[r], alliance[r], r, table_size, table_cover, table_period, outline,
                    corners, blocks, placed, noise[i, r], out[i, r])  # fmt: skip


@nb.njit(cache=True, error_model="numpy", parallel=True)
def _see_worlds(p, cams, ego, ego_vel, robots, robot_vel, kind, solid, wear, alliance, table_size,
                table_cover, table_period, outline, own, noise, out):  # fmt: skip
    for w in nb.prange(ego.shape[0]):
        see_world(p, cams, ego[w], ego_vel[w], robots[w], robot_vel[w], kind[w], solid[w], wear[w],
                  alliance[w], table_size, table_cover, table_period, outline, own, noise[w],
                  out[w])  # fmt: skip


def draw_noise(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """``noise`` without memory: the slow columns are independent too."""
    noise = rng.standard_normal((*shape, NOISES))
    noise[..., : Noise.RANGE] = rng.random((*shape, 2))
    return noise


def see(
    p: Params,
    table: Table,
    cams: np.ndarray,  # (C, 7) x, y, z, yaw in our frame, horizontal and vertical fov, focal px
    ego: np.ndarray,  # (W, 3) x, y, yaw
    ego_vel: np.ndarray,  # (W, 3) field vx, vy, yaw rate
    robots: np.ndarray,  # (W, N, 3)
    robot_vel: np.ndarray,  # (W, N, 2)
    kind: np.ndarray,  # (W, N) row of the table, ABSENT for none
    alliance: np.ndarray,  # (W, N) 1 red, 2 blue
    outline: np.ndarray,  # (E, 5) occluding edges x0, y0, x1, y1 and the height they reach
    noise: np.ndarray,  # (W, C, N, NOISES)
    *,
    wear: np.ndarray | None = None,  # (W, N) 0 new to 1 worn out
    solid: np.ndarray | None = None,  # (W, N) whether it hides what is behind it
    own: np.ndarray | None = None,  # (S, 4) edges of our own mechanisms, in our frame
) -> np.ndarray:
    """What every camera reports in every world: ``out[W, C, N, FIELDS]``, indexed by ``Out``."""
    w, n = kind.shape
    wear = np.zeros((w, n)) if wear is None else wear
    solid = np.ones((w, n), bool) if solid is None else solid
    own = np.zeros((0, 4)) if own is None else own
    out = np.empty((w, cams.shape[0], n, FIELDS))
    # One set of array types, or numba compiles again.
    cams, outline, own = (np.array(a, float) for a in (cams, outline, own))
    ego, ego_vel, robots, robot_vel, wear, noise = (
        np.require(a, float, "CW") for a in (ego, ego_vel, robots, robot_vel, wear, noise)
    )
    kind, alliance = np.array(kind, np.int64), np.array(alliance, np.int64)
    solid = np.array(solid, bool)
    fixed = (table.size, table.cover, table.period, outline, own)
    if w == 1:
        see_world(p, cams, ego[0], ego_vel[0], robots[0], robot_vel[0], kind[0], solid[0], wear[0],
                  alliance[0], *fixed, noise[0], out[0])  # fmt: skip
    else:
        _see_worlds(p, cams, ego, ego_vel, robots, robot_vel, kind, solid, wear, alliance, *fixed,
                    noise, out)  # fmt: skip
    return out
