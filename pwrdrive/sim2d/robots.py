"""Bumper outlines of real robots, from `assets/robots/bumpers.toml`, whose head describes the
format, and `catalogue.toml`, which `catalogue.py` writes. What collides and what is observed both come from here."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .physics import MAX_PARTS, MAX_VERTS, Shapes

TABLE = Path(__file__).resolve().parents[2] / "assets" / "robots" / "bumpers.toml"
CATALOGUE = TABLE.with_name("catalogue.toml")
OUR_TEAM = 4765
SIDES = ("front", "left", "rear", "right")
GAP, SEEN, BLOCKED = 0, 1, 2
MAX_SPANS = 24
CEILING = 0.5652  # m, under a trench
KEYS = {
    "name", "team", "season", "source", "frame", "bumper", "covered", "blocked", "height", "mass",
    "moi", "weight", "split", "part",
}  # fmt: skip


@dataclass(frozen=True)
class Robots:
    names: tuple[str, ...]
    shapes: Shapes
    spans: np.ndarray  # (K, MAX_SPANS, 5) x0 y0 x1 y1 on the bumper's face, then GAP SEEN BLOCKED
    n_spans: np.ndarray  # (K,)
    size: np.ndarray  # (K, 2) over the bumpers
    mass: np.ndarray  # (K,) NaN where the table does not say
    moi: np.ndarray
    weight: np.ndarray  # (K,) sums to 1
    ours: np.ndarray  # (K,) weights again, of our own robot alone; all of them if it is not there

    def index(self, name: str) -> int:
        return self.names.index(name)


def _pairs(entry: dict, key: str, side: str, half: float, default):
    out = [tuple(map(float, p)) for p in entry.get(key, {}).get(side, default)]
    for lo, hi in out:
        if not -half - 1e-6 <= lo < hi <= half + 1e-6:
            raise ValueError(f"{entry['name']}: {key} {side} [{lo}, {hi}] is outside +-{half:.4f}")
    if any(a[1] > b[0] for a, b in zip(out, out[1:], strict=False)):
        raise ValueError(f"{entry['name']}: {key} {side} must be sorted and must not overlap")
    return out


def _on_side(side: str, half, a: float, b: float, depth: float = 0.0):
    """A strip of a side as a rectangle `depth` deep, counter-clockwise from its outer edge."""
    hx, hy = half
    if side == "front":
        return [(hx, a), (hx, b), (hx - depth, b), (hx - depth, a)]
    if side == "rear":
        return [(-hx, b), (-hx, a), (-hx + depth, a), (-hx + depth, b)]
    if side == "left":
        return [(b, hy), (a, hy), (a, hy - depth), (b, hy - depth)]
    return [(a, -hy), (b, -hy), (b, -hy + depth), (a, -hy + depth)]


def _convex(points) -> bool:
    p = np.asarray(points)
    e = np.roll(p, -1, 0) - p
    f = np.roll(e, -1, 0)
    return bool((e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0] > -1e-12).all())


def _parts(entry: dict):
    """(outline, radius, soft) of everything solid: one box if the bumper has no gap, else the
    frame and every covered strip."""
    half = np.array(entry["bumper"], float) / 2
    bare = np.array(entry["frame"], float) / 2
    if (bare > half + 1e-9).any():
        raise ValueError(f"{entry['name']}: the frame is larger than the bumper")
    whole = True
    strips = []
    for side in SIDES:
        along, depth = (half[1], half[0] - bare[0]) if side in ("front", "rear") else (
            half[0], half[1] - bare[1],
        )  # fmt: skip
        spans = _pairs(entry, "covered", side, along, [(-along, along)])
        whole &= len(spans) == 1 and spans[0][1] - spans[0][0] > 2 * along - 1e-6
        strips += [_on_side(side, half, a, b, depth) for a, b in spans if depth > 1e-6]
    box = lambda h: [(h[0], -h[1]), (h[0], h[1]), (-h[0], h[1]), (-h[0], -h[1])]  # noqa: E731
    out = [(box(half), 0.0, False)] if whole else [(box(bare), 0.0, False)]
    if not whole:
        out += [(s, 0.0, False) for s in strips]
    for p in entry.get("part", []):
        o = [tuple(map(float, q)) for q in p["outline"]]
        if not 2 <= len(o) <= MAX_VERTS or (len(o) > 2 and not _convex(o)):
            raise ValueError(f"{entry['name']}: a part needs 2 to 8 corners, convex, anticlockwise")
        out.append((o, float(p.get("radius", 0.0)), bool(p.get("soft", False))))
    if len(out) > MAX_PARTS:
        raise ValueError(f"{entry['name']}: {len(out)} parts, at most {MAX_PARTS}")
    return out


def _spans(entry: dict):
    """The whole perimeter, cut where coverage or blocking changes."""
    half = np.array(entry["bumper"], float) / 2
    out = []
    for side in SIDES:
        along = half[1] if side in ("front", "rear") else half[0]
        covered = _pairs(entry, "covered", side, along, [(-along, along)])
        blocked = _pairs(entry, "blocked", side, along, [])
        cuts = sorted({-along, along, *(v for p in covered + blocked for v in p)})
        for a, b in zip(cuts, cuts[1:], strict=False):
            if b - a < 1e-6:
                continue
            m = 0.5 * (a + b)
            kind = GAP
            if any(lo <= m <= hi for lo, hi in covered):
                kind = BLOCKED if any(lo <= m <= hi for lo, hi in blocked) else SEEN
            (x0, y0), (x1, y1) = _on_side(side, half, a, b)[:2]
            out.append((x0, y0, x1, y1, kind))
    if len(out) > MAX_SPANS:
        raise ValueError(f"{entry['name']}: {len(out)} spans, at most {MAX_SPANS}")
    return out


def load_robots(path: str | Path | None = None, names=None) -> Robots:
    table = []
    for file in (TABLE, CATALOGUE) if path is None else (path,):
        table += tomllib.loads(Path(file).read_text())["robot"]
    if names is not None:
        table = [next(e for e in table if e["name"] == n) for n in names]
    n = len(table)
    verts = np.zeros((n, MAX_PARTS, MAX_VERTS, 2))
    count, radius = np.zeros((n, MAX_PARTS), np.int64), np.zeros((n, MAX_PARTS))
    soft, parts, reach = np.zeros((n, MAX_PARTS)), np.zeros(n, np.int64), np.zeros(n)
    spans, n_spans = np.zeros((n, MAX_SPANS, 5)), np.zeros(n, np.int64)
    for k, e in enumerate(table):
        if set(e) - KEYS:
            raise ValueError(f"{e.get('name')}: unknown keys {sorted(set(e) - KEYS)}")
        for p, (outline, r, gives) in enumerate(_parts(e)):
            verts[k, p, : len(outline)] = outline
            count[k, p], radius[k, p], soft[k, p] = len(outline), r, gives
            reach[k] = max(reach[k], np.hypot(*np.transpose(outline)).max() + r)
            parts[k] = p + 1
        s = _spans(e)
        spans[k, : len(s)], n_spans[k] = s, len(s)
    weight = np.array(
        [0.0 if e.get("split") == "held_out" else float(e.get("weight", 1.0)) for e in table]
    )
    ours = weight * np.array([e["team"] == OUR_TEAM for e in table])
    ours = ours if ours.any() else weight
    optional = lambda key: np.array([float(e.get(key, np.nan)) for e in table])  # noqa: E731
    return Robots(
        names=tuple(e["name"] for e in table),
        shapes=Shapes(verts, count, radius, soft, parts, reach,
                      np.nan_to_num(optional("height"), nan=0.0) >= CEILING),
        spans=spans, n_spans=n_spans, size=np.array([e["bumper"] for e in table], float),
        mass=optional("mass"), moi=optional("moi"), weight=weight / weight.sum(),
        ours=ours / ours.sum(),
    )  # fmt: skip
