"""What a person sees of a collision: the drawn robot against the drawn field.

    uv run python -m tests.collision_drawn a_col_v OUT.json
    uv run python -m tests.collision_drawn a_col_2 OUT.json
"""

from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from pwrdrive.app.cli import _try_build_visual
from pwrdrive.core.model import build_mjcf, intake_collider_pose, wrist_qpos
from tests import collision_lib as lib

DRAWN_PARTS = {
    "chassis", "bumper", "climber_inner", "climber_outer", "index_wrist", "turret", "turret_gear",
}  # fmt: skip
UNCOVERED_M = 0.010
PHANTOM_M = 0.015
SLICE_M = 0.05
# How closely the drawn surface is searched.
SAME_M = 0.001
WRIST_ANGLES = (0.005, *(round(0.02 * k, 2) for k in range(1, 17)), 0.055, 0.338)
TURRET_ANGLES = tuple(math.radians(a) for a in range(-180, 180, 45))
SIDES = ("front", "left", "top", "rear", "right", "bottom")
VISIBLE_M = 0.025
VISIBLE_S = 0.060
SHALLOW_M = 0.012
SHALLOW_S = 0.500
NEVER_M = 0.040


def cad_config():
    config = lib.robot_config((3.0, 1.0, 0.0))
    return config.model_copy(
        update={"render": config.render.model_copy(update={"meshes": True})}
    )


def cad_visual():
    bundle = _try_build_visual(cad_config())
    assert bundle is not None, "CAD assets are missing or unreadable: run `make assets`"
    return bundle


def cad_model(visual, *extra: dict[str, str]) -> mujoco.MjModel:
    """The CAD scene, with extra geoms on robot 0."""
    root = ET.fromstring(build_mjcf(cad_config(), visual=visual))
    body = root.find(".//body[@name='robot0']")
    for geom in extra:
        ET.SubElement(body, "geom", geom)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Surface:
    """The first drawn surface met when looking along one axis at one side of an obstacle, read by
    rays on a 10 mm grid. Coordinates are those of the scene the obstacle stands in."""

    CELL = 0.010
    TILE = 25
    STEP_BACK = 0.10

    def __init__(self, scene, geoms: list[int], axis: int, sign: float, lo, hi, reach: float,
                 up=0.0, wrist=0.0):  # fmt: skip
        self.geoms = geoms
        self.scene, self.axis, self.sign, self.reach = scene, axis, sign, reach
        self.face = hi[axis] if sign > 0 else lo[axis]
        self.across = [k for k in range(3) if k != axis]
        self.lo = np.array([lo[k] for k in self.across]) - 0.05
        size = np.array([hi[k] for k in self.across]) + 0.05 - self.lo
        self.shape = np.ceil(size / self.CELL).astype(int)
        self.at = np.full(self.shape, np.nan)
        self.read = np.zeros(self.shape // self.TILE + 1, bool)
        self.shift, self.wrist = np.array([0.0, 0.0, up]), wrist

    def depth(self, pts: np.ndarray) -> np.ndarray:
        """How far each point is behind the surface; -inf where nothing is drawn."""
        cell = np.floor((pts[:, self.across] - self.lo) / self.CELL).astype(int)
        on = ((cell >= 0) & (cell < self.shape)).all(axis=1)
        out = np.full(len(pts), -np.inf)
        a, b = cell[on].T
        for tile in {*zip(a // self.TILE, b // self.TILE, strict=True)}:
            if not self.read[tile]:
                self._look(*tile)
        behind = self.sign * (self.at[a, b] - pts[on, self.axis])
        out[on] = np.where(np.isnan(behind), -np.inf, behind)
        return out

    def _look(self, ta: int, tb: int) -> None:
        self.read[ta, tb] = True
        self.scene.pose_wrist(self.wrist)
        ray = np.zeros(3)
        ray[self.axis] = -self.sign
        start = self.face + self.sign * self.STEP_BACK
        geom, only = np.zeros(1, np.int32), np.array([0, 0, 0, 0, 0, 1], np.uint8)
        groups = self.scene.m.geom_group.copy()
        self.scene.m.geom_group[:] = 0
        self.scene.m.geom_group[self.geoms] = 5
        eye = np.zeros(3)
        eye[self.axis] = start
        for a in range(ta * self.TILE, min((ta + 1) * self.TILE, self.shape[0])):
            for b in range(tb * self.TILE, min((tb + 1) * self.TILE, self.shape[1])):
                eye[self.across] = self.lo + (np.array([a, b]) + 0.5) * self.CELL
                d = mujoco.mj_ray(
                    self.scene.m, self.scene.d, eye + self.shift, ray, only, 1, -1, geom
                )
                if 0.0 <= d <= self.reach + self.STEP_BACK:
                    self.at[a, b] = start - self.sign * d
        self.scene.m.geom_group[:] = groups


class Robot:
    """What is drawn and what is solid on robot 0, in its own frame with z up from the carpet."""

    def __init__(self, model, data) -> None:
        self.m, self.d = model, data
        self.root = model.body("robot0").id
        self.drawn: dict[str, list[int]] = defaultdict(list)
        self.solid: dict[str, int] = {}
        for g in range(model.ngeom):
            if model.body_rootid[model.geom_bodyid[g]] != self.root:
                continue
            name = model.geom(g).name.removeprefix("robot0_")
            if model.geom_contype[g] or model.geom_conaffinity[g]:
                self.solid[name] = g
            elif self._visible(g):
                self.drawn[name.removeprefix("mesh_").split("__p")[0]].append(g)
        self._local = {g: self._triangles(g) for gs in self.drawn.values() for g in gs}
        self._seen: dict[tuple, tuple] = {}

    def _visible(self, g: int) -> bool:
        mat = self.m.geom_matid[g]
        alpha = self.m.mat_rgba[mat][3] if mat >= 0 else self.m.geom_rgba[g][3]
        return self.m.geom_group[g] < 3 and alpha > 0.0

    def _triangles(self, g: int) -> np.ndarray:
        m = self.m
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            v = lib.box(-m.geom_size[g], m.geom_size[g]).verts
            return v[ConvexHull(v).simplices]
        assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH, f"cannot read {m.geom(g).name}"
        k = m.geom_dataid[g]
        v0, f0 = m.mesh_vertadr[k], m.mesh_faceadr[k]
        verts = m.mesh_vert[v0 : v0 + m.mesh_vertnum[k]].astype(float)
        return verts[m.mesh_face[f0 : f0 + m.mesh_facenum[k]]]

    def _to_robot(self, g: int, pts: np.ndarray) -> np.ndarray:
        rot, base = self.d.geom_xmat[g].reshape(3, 3), self.d.xmat[self.root].reshape(3, 3)
        out = (pts @ rot.T + self.d.geom_xpos[g] - self.d.xpos[self.root]) @ base
        out[..., 2] += lib.FLOOR_TO_BODY
        return out

    def triangles(self, part: str) -> np.ndarray:
        return self._once(part, "triangles", lambda: np.vstack(
            [self._to_robot(g, self._local[g]) for g in self.drawn[part]]))  # fmt: skip

    def loose_triangles(self, part: str, shapes: list) -> np.ndarray:
        """Those not wholly within 10 mm of any one of the shapes, which must not move."""

        def make():
            tri = self.triangles(part)
            for shape in shapes:
                reach = np.linalg.norm(_outward(tri.reshape(-1, 3), shape, False), axis=1)
                tri = tri[reach.reshape(-1, 3).max(axis=1) > UNCOVERED_M]
            return tri

        return self._once(part, "loose", make)

    def _once(self, part: str, what: object, make):
        """make(), kept for as long as the part stays where it is on the robot."""
        where = np.concatenate([self._to_robot(g, np.eye(3)).ravel() for g in self.drawn[part]])
        key = (part, what)
        if key not in self._seen or not np.allclose(self._seen[key][0], where, atol=1e-7, rtol=0):
            self._seen[key] = where, make()
        return self._seen[key][1]

    def drawn_hull(self, z0: float, z1: float) -> np.ndarray | None:
        parts = [
            self._once(p, (z0, z1), lambda p=p: _cut_corners(self.triangles(p), z0, z1))
            for p in self.drawn
        ]
        return _corners(np.vstack([p for p in parts if len(p)] or [np.zeros((0, 2))]))

    def shape(self, name: str) -> tuple[str, np.ndarray, float]:
        """(kind, defining points, radius): a box by its corners, a ball or capsule by its axis."""
        g = self.solid[name]
        size, kind = self.m.geom_size[g], self.m.geom_type[g]
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            corners = self._to_robot(g, lib.box(-size, size).verts)
            assert np.allclose(np.sort(np.abs(corners - corners.mean(axis=0)), axis=0),
                               np.abs(corners - corners.mean(axis=0)).max(axis=0)), (
                f"{name} is a tilted box: this test only measures upright ones")  # fmt: skip
            return "box", corners, 0.0
        if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            axis = np.array([[0.0, 0.0, -size[1]], [0.0, 0.0, size[1]]])
            return "round", self._to_robot(g, axis), float(size[0])
        assert kind == mujoco.mjtGeom.mjGEOM_SPHERE, f"cannot measure {name}"
        return "round", self._to_robot(g, np.zeros((2, 3))), float(size[0])


def _outward(points: np.ndarray, shape, plan: bool) -> np.ndarray:
    """From the nearest point of the collider to each point, zero inside it."""
    kind, pts, radius = shape
    p, q = points.copy(), pts.copy()
    if plan:
        p[:, 2] = q[:, 2] = 0.0
    if kind == "box":
        return p - np.clip(p, q.min(axis=0), q.max(axis=0))
    axis = q[1] - q[0]
    t = np.clip((p - q[0]) @ axis / max(axis @ axis, 1e-12), 0.0, 1.0)
    away = p - q[0] - t[:, None] * axis
    dist = np.linalg.norm(away, axis=1, keepdims=True)
    return away * np.maximum(1.0 - radius / np.maximum(dist, 1e-12), 0.0)


def _side(away: np.ndarray) -> np.ndarray:
    k = np.abs(away).argmax(axis=1)
    return k + 3 * (away[np.arange(len(k)), k] < 0.0)


def _slice_of(z: np.ndarray) -> np.ndarray:
    return np.floor(np.asarray(z) / SLICE_M + 1e-9).astype(int)


@dataclass
class Excess:
    """How far something sticks out within one 50 mm slice, and the box around where it does."""

    out: float
    lo: np.ndarray
    hi: np.ndarray

    def __or__(self, other: Excess) -> Excess:
        return Excess(max(self.out, other.out), np.minimum(self.lo, other.lo),
                      np.maximum(self.hi, other.hi))  # fmt: skip


Key = tuple[str, str, str]
Found = dict[Key, dict[int, Excess]]


def _keep(found: Found, key: Key, slab: int, out: np.ndarray, where: np.ndarray) -> None:
    new = Excess(float(np.max(out)), where.min(axis=0), where.max(axis=0))
    found[key][slab] = found[key][slab] | new if slab in found[key] else new


def _reach(tri: np.ndarray, shapes: list, plan: bool) -> tuple[np.ndarray, np.ndarray]:
    """(how far out, from the nearest collider point to there, there) at every corner.

    Distance to one convex collider is largest at a corner, so the whole triangle lies within
    min over colliders of max over corners. Triangles whose worst corner says over 1 mm less than
    that bridge two colliders, and are split until it does not: nothing hides between corners."""
    done = [(np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3)))]
    while len(tri):
        away = np.stack([_outward(tri.reshape(-1, 3), shape, plan) for shape in shapes])
        dist = np.linalg.norm(away, axis=2)
        near = dist.argmin(axis=0)
        corner = np.arange(len(near))
        at_corner = dist[near, corner].reshape(-1, 3)
        out = at_corner.max(axis=1)
        bound = dist.reshape(len(shapes), -1, 3).max(axis=2).min(axis=0)
        split = (bound > UNCOVERED_M) & (bound - out > SAME_M)
        k = np.flatnonzero(np.repeat(~split, 3))
        done.append((dist[near[k], k], away[near[k], k], tri.reshape(-1, 3)[k]))
        a, b, c = np.moveaxis(tri[split], 1, 0)
        ab, bc, ca = (a + b) / 2.0, (b + c) / 2.0, (c + a) / 2.0
        quarters = ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
        tri = np.concatenate([np.stack(q, axis=1) for q in quarters])
    return tuple(np.concatenate(x) for x in zip(*done, strict=True))


def uncovered(robot: Robot) -> Found:
    """Drawn surface further than 10 mm from every collider, in plan and in space."""
    found: Found = defaultdict(dict)
    shapes = [robot.shape(n) for n in sorted(robot.solid)]
    welded = [robot.shape(n) for n in robot.solid if n != "intake"]
    for part in robot.drawn:
        tri = robot.loose_triangles(part, welded)
        for view, plan in (("plan", True), ("space", False)):
            out, away, where = _reach(tri, shapes, plan)
            bad = out > UNCOVERED_M
            out, side, where = out[bad], _side(away[bad]), where[bad]
            slab = np.zeros(len(where), int) if plan else _slice_of(where[:, 2])
            for s, z in {*zip(side, slab, strict=True)}:
                here = (side == s) & (slab == z)
                _keep(found, (f"{view}: drawn {part}", "outside the colliders", SIDES[s]),
                      int(z), out[here], where[here])  # fmt: skip
    return found


def _corners(pts: np.ndarray) -> np.ndarray | None:
    if len(pts) < 3 or np.linalg.matrix_rank(pts - pts[0], tol=1e-6) < 2:
        return None
    return pts[ConvexHull(pts).vertices]


def _cut_corners(tri: np.ndarray, z0: float, z1: float) -> np.ndarray:
    """Plan corners of the part of the triangles between two heights."""
    z = tri[:, :, 2]
    tri = tri[(z.min(axis=1) <= z1) & (z.max(axis=1) >= z0)]
    a, b = tri.reshape(-1, 3), np.roll(tri, -1, axis=1).reshape(-1, 3)
    near = (np.minimum(a[:, 2], b[:, 2]) <= z1) & (np.maximum(a[:, 2], b[:, 2]) >= z0)
    a, b = a[near], b[near]
    rise = b[:, 2] - a[:, 2]
    flat = np.abs(rise) < 1e-9
    safe = np.where(flat, 1.0, rise)
    t0 = np.where(flat, 0.0, np.clip((z0 - a[:, 2]) / safe, 0.0, 1.0))
    t1 = np.where(flat, 1.0, np.clip((z1 - a[:, 2]) / safe, 0.0, 1.0))
    pts = np.vstack([(a + t[:, None] * (b - a))[:, :2] for t in (t0, t1)])
    corners = _corners(pts)
    return pts if corners is None else corners


def _section(shape, z: float) -> np.ndarray | None:
    """Outline of a collider cut at height z, as points at most 5 mm apart."""
    kind, pts, radius = shape
    if kind == "box":
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        if not lo[2] - 1e-9 <= z <= hi[2] + 1e-9:
            return None
        nx, ny = (int(s / 0.005) + 2 for s in (hi - lo)[:2])
        xs, ys = np.linspace(lo[0], hi[0], nx), np.linspace(lo[1], hi[1], ny)
        return np.vstack([
            *(np.column_stack([xs, np.full(nx, y)]) for y in (lo[1], hi[1])),
            *(np.column_stack([np.full(ny, x), ys]) for x in (lo[0], hi[0])),
        ])  # fmt: skip
    assert abs(pts[0, 2] - pts[1, 2]) < 0.002, "a capsule that is not level is not measured"
    r2 = radius**2 - (z - pts[:, 2].mean()) ** 2
    if r2 <= 0.0:
        return None
    around = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
    ring = math.sqrt(r2) * np.column_stack([np.cos(around), np.sin(around)])
    return np.vstack([p[:2] + ring for p in pts])


def _outside_hull(points: np.ndarray, hull: np.ndarray) -> np.ndarray:
    a, b = hull, np.roll(hull, -1, axis=0)
    ab = b - a
    rel = points[:, None] - a[None]
    t = np.clip((rel * ab).sum(axis=2) / (ab**2).sum(axis=1), 0.0, 1.0)
    away = rel - t[..., None] * ab
    k = (away**2).sum(axis=2).argmin(axis=1)
    inside = (ab[:, 0] * rel[..., 1] - ab[:, 1] * rel[..., 0] >= 0.0).all(axis=1)
    out = away[np.arange(len(k)), k]
    out[inside] = 0.0
    return out


NOTHING_DRAWN_M = 9.999


def phantom(robot: Robot) -> Found:
    """Collider outlines further than 15 mm outside the hull of what is drawn, over the whole
    height and in every 50 mm slice, cut also at each collider's own top, bottom and middle."""
    found: Found = defaultdict(dict)
    whole = robot.drawn_hull(-1.0, 2.0)
    hulls: dict[int, np.ndarray | None] = {}
    for name in robot.solid:
        shape = robot.shape(name)
        lo = shape[1][:, 2].min() - shape[2]
        hi = shape[1][:, 2].max() + shape[2]
        mid = (lo + hi) / 2.0
        for slab in range(int(_slice_of(lo)), int(_slice_of(hi - 1e-9)) + 1):
            z0, z1 = slab * SLICE_M, (slab + 1) * SLICE_M
            if slab not in hulls:
                hulls[slab] = robot.drawn_hull(z0, z1)
            for z in {max(z0, lo), min(z1, hi), min(max(z0, mid), z1), *np.linspace(z0, z1, 6)}:
                cut = _section(shape, z)
                if cut is None:
                    continue
                where = np.column_stack([cut, np.full(len(cut), z)])
                for view, hull, at in (("plan", whole, 0), ("slice", hulls[slab], slab)):
                    if hull is None:
                        _keep(found, (f"{view}: collider {name}", "outside the drawing", "all"),
                              at, NOTHING_DRAWN_M, where)  # fmt: skip
                        continue
                    away = _outside_hull(cut, hull)
                    out = np.linalg.norm(away, axis=1)
                    bad = out > PHANTOM_M
                    sides = _side(np.column_stack([away, np.zeros(len(away))]))
                    for side in set(sides[bad]):
                        here = bad & (sides == side)
                        _keep(found,
                              (f"{view}: collider {name}", "outside the drawing", SIDES[side]),
                              at, out[here], where[here])  # fmt: skip
    return found


def survey(at) -> Found:
    """Every disagreement over all wrist angles, and over all turret angles with the wrist at
    MIDDLE. `at` poses the robot."""
    found: Found = defaultdict(dict)
    poses = [(u, 0.0) for u in WRIST_ANGLES] + [(0.1, t) for t in TURRET_ANGLES]
    for u, turret in poses:
        robot = at(u, turret)
        for key, slabs in {**uncovered(robot), **phantom(robot)}.items():
            for slab, seen in slabs.items():
                found[key][slab] = found[key][slab] | seen if slab in found[key] else seen
    return found


@dataclass(frozen=True)
class Known:
    lo: np.ndarray
    hi: np.ndarray
    largest_mm: float
    mm_by_height: dict[int, float]
    fixed_by: str
    decision: str | None


def known() -> dict[Key, Known]:
    return {
        (e["what"], e["how"], e["side"]): Known(
            *np.array(e["region"]), e["largest_mm"],
            {round(z / SLICE_M): mm for z, mm in e["mm_by_height"]},
            e["fixed_by"], e.get("decision"),
        )
        for e in lib.load("outline_known_v1.toml")["violation"]
    }  # fmt: skip


def new_or_worse(found: Found) -> dict[str, list[str]]:
    """What is not on the known list, is larger than its bound there, or is out of its region."""
    listed, out = known(), {}
    for key, slabs in found.items():
        why = []
        for slab, seen in sorted(slabs.items()):
            mm, at = seen.out * 1000.0, f"{seen.out * 1000:.1f} mm at height {slab * SLICE_M:.2f}"
            if key not in listed:
                why.append(f"{at}, not listed")
            elif mm > min(listed[key].mm_by_height.get(slab, 0.0), listed[key].largest_mm):
                why.append(f"{at}, over {listed[key].mm_by_height.get(slab, 0.0)}")
            elif (seen.lo < listed[key].lo).any() or (seen.hi > listed[key].hi).any():
                box = f"{seen.lo.round(3).tolist()} to {seen.hi.round(3).tolist()}"
                why.append(f"{at}, out of its region: {box}")
        if why:
            out[" ".join(key)] = why
    return out


def _thinned(pts: np.ndarray, cell: float) -> np.ndarray:
    _, keep = np.unique(np.floor(pts / cell).astype(int), axis=0, return_index=True)
    return pts[keep]


def _points(tri: np.ndarray, edge: float = 0.02) -> np.ndarray:
    """The corners of a surface, one in every 3 mm cell that has any, and points between them so
    that no edge is longer than 20 mm."""
    corners, between = tri.reshape(-1, 3), []
    while len(tri):
        side = np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2)
        tri = tri[side.max(axis=1) > edge]
        side = np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2)
        n, k = np.arange(len(tri)), side.argmax(axis=1)
        a, b, c = tri[n, k], tri[n, (k + 1) % 3], tri[n, (k + 2) % 3]
        middle = (a + b) / 2.0
        between.append(middle)
        tri = np.concatenate([np.stack([a, middle, c], 1), np.stack([middle, b, c], 1)])
    return np.vstack([_thinned(corners, 0.003), _thinned(np.vstack(between), 0.010)])


class Scene:
    """The CAD scene, to read what is drawn. Its robot hangs 50 m up, out of the field's way."""

    HIGH = 50.0

    def __init__(self, model: mujoco.MjModel) -> None:
        self.m, self.d = model, mujoco.MjData(model)
        self.base = int(model.jnt_qposadr[model.body_jntadr[model.body("robot0").id]])
        self.wrist = int(model.joint("robot0_index_wrist_joint").qposadr[0])
        self.turret = int(model.joint("robot0_turret_joint").qposadr[0])
        self.d.qpos[self.base : self.base + 7] = [0.0, 0.0, self.HIGH, 1.0, 0.0, 0.0, 0.0]
        self.robot = Robot(model, self.d)
        self.pose_wrist(0.0)
        self._field: dict[tuple[str, int, float], Surface] = {}
        self._body: dict[tuple[float, int, float], Surface] = {}

    def robot_at(self, u: float, turret: float = 0.0) -> Robot:
        """The turret's rig axis points down, so it turns the other way."""
        self.d.qpos[self.turret] = -turret
        intake = self.m.geom("robot0_intake")
        intake.pos, intake.quat = intake_collider_pose(u, lib.FLOOR_TO_BODY)
        self.pose_wrist(u)
        return self.robot

    def pose_wrist(self, u: float) -> None:
        self.d.qpos[self.wrist] = wrist_qpos(u)
        mujoco.mj_kinematics(self.m, self.d)

    @cached_property
    def points(self) -> dict[str, np.ndarray]:
        """Of every drawn part, in the robot's frame, with the wrist at 0."""
        self.pose_wrist(0.0)
        out = {part: _points(self.robot.triangles(part)) for part in self.robot.drawn}
        fixed = np.vstack([v for part, v in out.items() if part != "index_wrist"])
        rim = ConvexHull(fixed[:, :2]).equations
        for part, v in out.items():
            if part != "index_wrist":
                # Nothing goes 150 mm into the robot from its side, past the rim, unseen.
                deep = (v[:, :2] @ rim[:, :2].T + rim[:, 2]).max(axis=1) < -0.15
                out[part] = v[~deep | (v[:, 2] < 0.15) | (v[:, 2] > 0.45)]
        return out

    def wrist_motion(self, u: float) -> tuple[np.ndarray, np.ndarray]:
        """(rotation, shift) that takes the wrist's points from 0 to u in the robot's frame."""
        g = self.robot.drawn["index_wrist"][0]
        frames = []
        for angle in (0.0, u):
            self.pose_wrist(angle)
            origin = self.robot._to_robot(g, np.zeros((1, 3)))[0]
            frames.append((origin, (self.robot._to_robot(g, np.eye(3)) - origin).T))
        (o0, r0), (o1, r1) = frames
        rot = r1 @ r0.T
        return rot, o1 - rot @ o0

    def field_surface(self, solid: str, axis: int, sign: float) -> Surface:
        key = (solid, axis, sign)
        if key not in self._field:
            v = lib.solids()[solid].verts
            lo, hi = v.min(axis=0), np.minimum(v.max(axis=0), [np.inf, np.inf, 0.8])
            drawing = next(d for start, d in DRAWN_AS.items() if solid.startswith(start))
            geoms = [g for g in range(self.m.ngeom) if drawing in self.m.geom(g).name]
            assert geoms, f"no drawing of {solid}"
            self._field[key] = Surface(self, geoms, axis, sign, lo, hi, reach=0.35)
        return self._field[key]

    def robot_surface(self, u: float, axis: int, sign: float) -> Surface:
        """Of a robot like ours, the wrist rounded to 0.01 rotations, which is 3 mm at the roller.
        Without its climber, which is followed as a part in its own right."""
        u = round(u, 2)
        key = (u, axis, sign)
        if key not in self._body:
            parts = [p for p in self.robot.drawn if "climber" not in p]
            geoms = [g for p in parts for g in self.robot.drawn[p]]
            self._body[key] = Surface(
                self, geoms, axis, sign,
                np.array([-0.75, -0.55, 0.0]), np.array([0.75, 0.55, 0.75]),
                reach=1.5, up=self.HIGH - lib.FLOOR_TO_BODY, wrist=u,
            )  # fmt: skip
        return self._body[key]


def _sides(centre: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> list[tuple[int, float]]:
    """The sides of a box that a point outside it faces."""
    return [(k, 1.0) for k in range(3) if centre[k] > hi[k]] + [
        (k, -1.0) for k in range(3) if centre[k] < lo[k]
    ]


def _behind(pts: np.ndarray, surfaces: list[Surface]) -> np.ndarray:
    return np.min([s.depth(pts) for s in surfaces], axis=0)


NEAR_M = 0.12
# Which field mesh draws which collider, by the start and by a part of their names.
DRAWN_AS = {
    "alliance_wall": "Perimeter", "guardrail": "Perimeter", "hub": "Hub", "tower": "Tower",
    "outpost": "Outpost", "trench": "Trench", "bump": "Bump",
}  # fmt: skip
DRAWN_SAMPLE_M = 0.004
# Holds everything drawn of a robot at every wrist angle.
DRAWN_BOX = np.array([[-0.54, -0.45, -0.1], [0.66, 0.45, 0.8]])


def drawn_crossings(scene: Scene, tr: lib.Trace, d: lib.Depths) -> dict:
    """{(drawn part, obstacle): Crossing}. A point is in an obstacle when it is behind the first
    drawn surface on every side the robot's centre faces, and as deep as the nearest of them."""
    close = np.max(list(d.sampled.values()), axis=0) > -NEAR_M
    poses = lib.poses_between(tr, np.flatnonzero(close), DRAWN_SAMPLE_M)
    tick = poses.substep // lib.SUBSTEPS_PER_TICK
    n, moved_m = lib.SUBSTEPS_PER_TICK, lib.travel(tr)
    solids = {k[1] for k, v in d.sampled.items() if v.max() > -NEAR_M and "robot1" not in k[1]}
    found: dict[tuple[str, str], np.ndarray] = defaultdict(lambda: np.zeros(len(poses.t)))
    for k in np.unique(tick):
        at = np.flatnonzero(tick == k)
        pts = _posed(scene, float(poses.u[at[0]]))
        world = {p: lib._world(v, poses.qpos[at[:1]])[0] for p, v in pts.items()}
        centre = poses.qpos[at[0], :3]
        # What the robot covers in the tick, and 20 mm for a drawing ahead of its collider.
        slack = moved_m[int(k) * n : (int(k) + 1) * n].sum() + 0.02
        for name in solids:
            v = lib.solids()[name].verts
            lo, hi = v.min(axis=0), v.max(axis=0)
            surfaces = [scene.field_surface(name, *side) for side in _sides(centre, lo, hi)]
            for part, w in world.items():
                near = ((w > lo - slack) & (w < hi + slack)).all(axis=1)
                for s in surfaces:
                    near &= s.sign * (w[:, s.axis] - s.face) < slack
                if near.any():
                    moved = lib._world(pts[part][near], poses.qpos[at])
                    found[part, name][at] = _deepest(moved, surfaces)
        if poses.other_qpos is not None:
            theirs = _posed(scene, float(poses.other_u[at[0]]))
            for who, mine, me, other, u in (
                ("", pts, poses.qpos[at], poses.other_qpos[at], float(poses.other_u[at[0]])),
                ("robot1 ", theirs, poses.other_qpos[at], poses.qpos[at], float(poses.u[at[0]])),
            ):
                for part, v in mine.items():
                    local = lib._into(lib._world(v, me[:1]), other[:1])[0]
                    near = (local < DRAWN_BOX[1] + slack).all(axis=1)
                    near &= (local > DRAWN_BOX[0] - slack).all(axis=1)
                    if not near.any():
                        continue
                    c = lib._into(me[:1, None, :3], other[:1])[0, 0]
                    c[2] = 0.3
                    half = np.array([0.4572, 0.4572, 1.0])
                    surfaces = [scene.robot_surface(u, *side) for side in _sides(c, -half, half)]
                    moved = lib._into(lib._world(v[near], me), other)
                    found[who + part, "our robot" if who else "robot1"][at] = _deepest(
                        moved, surfaces
                    )
    return {k: lib.Crossing(poses.t, poses.dt, v) for k, v in found.items() if v.max() > 0.0}


def _posed(scene: Scene, u: float) -> dict[str, np.ndarray]:
    rot, shift = scene.wrist_motion(u)
    return {**scene.points, "index_wrist": scene.points["index_wrist"] @ rot.T + shift}


def _deepest(moved: np.ndarray, surfaces: list[Surface]) -> np.ndarray:
    depth = _behind(moved.reshape(-1, 3), surfaces).reshape(moved.shape[:2])
    return np.maximum(depth.max(axis=1), 0.0)


def verdict(found: dict[tuple[str, str], lib.Crossing]) -> tuple[str, dict[str, float]]:
    """PASS, FAIL, or OPEN when only parts waiting for a decision of the owner fail."""
    waiting = {k[0].rpartition("drawn ")[2]: e.decision for k, e in known().items() if e.decision}

    def judged(parts: dict) -> tuple[bool, dict[str, float]]:
        if not parts:
            return True, lib.Crossing(np.zeros(0), np.zeros(0), np.zeros(0)).stats()
        n = lib.deepest_of(parts)[0].stats()
        return (
            n["total_ms_over_25_mm"] <= VISIBLE_S * 1000.0
            and n["total_ms_over_12_mm"] <= SHALLOW_S * 1000.0
            and n["peak_mm"] <= NEVER_M * 1000.0
        ), n

    good, numbers = judged(found)
    if good:
        return "PASS", numbers
    rest = {k: v for k, v in found.items() if k[0].removeprefix("robot1 ") not in waiting}
    if judged(rest)[0]:
        return f"OPEN {'/'.join(sorted(set(waiting.values())))}", numbers
    return "FAIL", numbers


def _rounded(stats: dict[str, float]) -> dict[str, float]:
    return {k: round(float(v), 3 if k == "at_s" else 1) for k, v in stats.items()}


def write_a_col_v(scene: Scene) -> dict:
    cases = {}
    for i in lib.case_ids():
        if lib.case(i)["kind"] == "ball":
            continue
        found = drawn_crossings(scene, lib.trace(i), lib.depths(i))
        word, numbers = verdict(found)
        row = {"verdict": word, "drawn": _rounded(numbers), "parts": {
            f"{part} in {solid}": _rounded(c.stats()) for (part, solid), c in found.items()
        }}  # fmt: skip
        for by, crossings in (("outline", lib.outline_crossings(i)),
                              ("contact", lib.contact_crossings(i))):  # fmt: skip
            if crossings:
                row[by] = _rounded(lib.deepest_of(crossings)[0].stats())
        cases[i] = row
        print(f"{word:<8} {i:<36} {row['drawn']}", flush=True)
    return {"limits": {"total_ms_over_25_mm": 60, "total_ms_over_12_mm": 500, "peak_mm": 40},
            "cases": cases}  # fmt: skip


def write_a_col_2(scene: Scene) -> dict:
    found = survey(scene.robot_at)
    rows = [
        {"what": k[0], "how": k[1], "side": k[2],
         "largest_mm": round(max(e.out for e in slabs.values()) * 1000.0, 1),
         "region": [np.min([e.lo for e in slabs.values()], axis=0).round(4).tolist(),
                    np.max([e.hi for e in slabs.values()], axis=0).round(4).tolist()],
         "mm_by_height": [[round(z * SLICE_M, 2), round(e.out * 1000.0, 1)]
                          for z, e in sorted(slabs.items())]}
        for k, slabs in sorted(found.items())
    ]  # fmt: skip
    return {"violations": rows, "new_or_worse_than_listed": new_or_worse(found)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter)  # fmt: skip
    parser.add_argument("check", choices=["a_col_v", "a_col_2"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    scene = Scene(cad_model(cad_visual()))
    result = {"a_col_v": write_a_col_v, "a_col_2": write_a_col_2}[args.check](scene)
    args.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
