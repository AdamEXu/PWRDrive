from __future__ import annotations

import math
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from pwrdrive.config.models import Alliance, Config, FuelConfig, MatchConfig, RobotEntry
from pwrdrive.core.sim import Controls, Sim

SCENARIOS = Path(__file__).parent / "scenarios"
# The cases and their depths were measured on this field.
OLD_FIELD = Path(__file__).parents[1] / "assets" / "field" / "rebuilt_2026.toml"
WRIST = {"AUTO": -1, "BOTTOM": 0, "MIDDLE": 1, "TOP": 2}
SUBSTEP_S = 0.004
SUBSTEPS_PER_TICK = 5
SAMPLE_M = 0.001
CLASS_OF = {"robot": "CONTACT", "clear": "CONTACT", "ceiling": "ANALYTIC", "ball": "BALL"}


@cache
def load(name: str) -> dict[str, Any]:
    with (SCENARIOS / name).open("rb") as fh:
        return tomllib.load(fh)


@dataclass(frozen=True)
class Polytope:
    verts: np.ndarray
    normals: np.ndarray
    edges: np.ndarray

    @property
    def edge_dirs(self) -> np.ndarray:
        d = self.edges[:, 1] - self.edges[:, 0]
        return d / np.linalg.norm(d, axis=1, keepdims=True)


def extruded(profile_xz: list[tuple[float, float]], y0: float, y1: float) -> Polytope:
    p = np.asarray(profile_xz, float)
    n = len(p)
    near = np.column_stack([p[:, 0], np.full(n, y0), p[:, 1]])
    far = np.column_stack([p[:, 0], np.full(n, y1), p[:, 1]])
    centre = p.mean(axis=0)
    normals = [(0.0, -1.0, 0.0), (0.0, 1.0, 0.0)]
    edges = []
    for i in range(n):
        j = (i + 1) % n
        dx, dz = p[j] - p[i]
        nrm = np.array([dz, -dx]) / math.hypot(dx, dz)
        if nrm @ (p[i] - centre) < 0:
            nrm = -nrm
        normals.append((nrm[0], 0.0, nrm[1]))
        edges += [(near[i], near[j]), (far[i], far[j]), (near[i], far[i])]
    return Polytope(np.vstack([near, far]), np.asarray(normals, float), np.asarray(edges, float))


def box(lo: Any, hi: Any) -> Polytope:
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    return extruded([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], y0, y1)


def _min_overlap(
    dirs: np.ndarray, a: np.ndarray, b: np.ndarray, radius: float
) -> np.ndarray:
    """a (V,3) fixed, b (N,W,3) moving, dirs (N,K,3): the smallest overlap over +-dirs."""
    norm = np.linalg.norm(dirs, axis=2, keepdims=True)
    unit = np.divide(dirs, norm, out=np.zeros_like(dirs), where=norm > 1e-9)
    pa = np.einsum("nkc,vc->nkv", unit, a)
    pb = np.einsum("nkc,nwc->nkw", unit, b)
    overlap = np.minimum(
        pa.max(axis=2) - pb.min(axis=2), pb.max(axis=2) - pa.min(axis=2)
    ) + radius
    overlap[norm[..., 0] <= 1e-9] = np.inf
    return overlap.min(axis=1)


def capsule_penetration(ends: np.ndarray, radius: float, solid: Polytope) -> np.ndarray:
    """Exact depth of a capsule in a convex solid, negative when apart. ends is (N,2,3)."""
    n = len(ends)
    axis = ends[:, 1] - ends[:, 0]
    dirs = [np.broadcast_to(solid.normals, (n, *solid.normals.shape))]
    dirs.append(np.cross(axis[:, None, :], solid.edge_dirs[None]))
    e0, ed = solid.edges[:, 0], solid.edges[:, 1] - solid.edges[:, 0]
    for k in range(2):
        rel = ends[:, k][:, None, :] - e0[None]
        t = np.clip(np.einsum("nec,ec->ne", rel, ed) / (ed**2).sum(axis=1), 0.0, 1.0)
        dirs.append(rel - t[..., None] * ed[None])
    rel = solid.verts[None] - ends[:, 0][:, None, :]
    t = np.clip(np.einsum("nvc,nc->nv", rel, axis) / (axis**2).sum(axis=1)[:, None], 0.0, 1.0)
    dirs.append(rel - t[..., None] * axis[:, None, :])
    return _min_overlap(np.concatenate(dirs, axis=1), solid.verts, ends, radius)


def capsules_penetration(a: np.ndarray, ra: float, b: np.ndarray, rb: float) -> np.ndarray:
    """Depth between two capsules by dense search along one axis, exact to under 0.1 mm."""
    s = np.linspace(0.0, 1.0, 101)
    pa = a[:, 0][:, None] + s[None, :, None] * (a[:, 1] - a[:, 0])[:, None]
    bd = b[:, 1] - b[:, 0]
    t = np.clip(
        np.einsum("nsc,nc->ns", pa - b[:, 0][:, None], bd) / (bd**2).sum(axis=1)[:, None], 0, 1
    )
    gap = np.linalg.norm(pa - b[:, 0][:, None] - t[..., None] * bd[:, None], axis=2).min(axis=1)
    return ra + rb - gap


def solids_penetration(verts: np.ndarray, body: Polytope, rot: np.ndarray, solid: Polytope):
    """Depth of a moving convex solid, by separating axes. rot (N,3,3) turns body into solid."""
    n = len(verts)
    dirs = [np.broadcast_to(solid.normals, (n, *solid.normals.shape))]
    dirs.append(np.einsum("nij,kj->nki", rot, body.normals))
    be = np.einsum("nij,kj->nki", rot, np.unique(np.round(np.abs(body.edge_dirs), 9), axis=0))
    se = np.unique(np.round(solid.edge_dirs, 9), axis=0)
    dirs.append(np.cross(be[:, :, None, :], se[None, None]).reshape(n, -1, 3))
    return _min_overlap(np.concatenate(dirs, axis=1), solid.verts, verts, 0.0)


def rotations(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(quat / np.linalg.norm(quat, axis=1, keepdims=True), 1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1),
        ],
        axis=1,
    )


class Outline:
    """Our robot's solid outline, from the numbers in colliders_v1.toml and nothing else."""

    def __init__(self) -> None:
        inv = load("colliders_v1.toml")
        self.body = box(inv["outline"]["box_lo"], inv["outline"]["box_hi"])
        arm = inv["outline"]["intake"]
        self.hinge = np.array(arm["hinge_xz"])
        self.arm_radius = arm["arm_radius"]
        self.rest_angle = math.radians(arm["rest_angle_deg"])
        self.y_mid = arm["y_mid"]
        self.half_len = arm["half_length"]
        self.radius = arm["radius"]
        self.wheels = np.array(inv["outline"]["wheels"])
        self.wheel_radius = inv["outline"]["wheel_radius"]
        self.max_reach = math.hypot(*np.abs(self.body.verts).max(axis=0)[:2]) + 0.25

    def intake_ends(self, u: np.ndarray) -> np.ndarray:
        """Roller axis ends in the robot frame at wrist angle u (rotations), floor datum z."""
        a = self.rest_angle + 2.0 * math.pi * np.asarray(u, float)
        x = self.hinge[0] + self.arm_radius * np.cos(a)
        z = self.hinge[1] + self.arm_radius * np.sin(a)
        lo = np.stack([x, np.full_like(x, self.y_mid - self.half_len), z], axis=-1)
        hi = np.stack([x, np.full_like(x, self.y_mid + self.half_len), z], axis=-1)
        return np.stack([lo, hi], axis=1)


FLOOR_TO_BODY = 0.25


@cache
def outline() -> Outline:
    return Outline()


@cache
def solids() -> dict[str, Polytope]:
    out: dict[str, Polytope] = {}
    for s in load("colliders_v1.toml")["solid"]:
        if "profile_xz" in s:
            out[s["name"]] = extruded([tuple(p) for p in s["profile_xz"]], *s["y"])
        else:
            out[s["name"]] = box(s["lo"], s["hi"])
    return out


@dataclass(frozen=True)
class Contact:
    tick: int
    sub: int
    ours: str
    other: str
    depth: float
    approach: float
    nz: float


@dataclass
class Trace:
    case: dict[str, Any]
    qpos: np.ndarray
    pre_qvel: np.ndarray
    u: np.ndarray
    other_qpos: np.ndarray | None
    other_u: np.ndarray | None
    pre_qpos: np.ndarray
    pre_other_qpos: np.ndarray | None
    tick_qpos: np.ndarray
    tick_speed: np.ndarray
    contacts: list[Contact]
    events: list[tuple[int, str, tuple]]
    ball_pos: np.ndarray | None = None
    ball_vel: np.ndarray | None = None

    @property
    def first(self) -> Contact | None:
        return self.contacts[0] if self.contacts else None

    def index(self, c: Contact) -> int:
        return c.tick * SUBSTEPS_PER_TICK + c.sub


@contextmanager
def every_physics_step(before, after) -> Iterator[None]:
    real = mujoco.mj_step

    def step(model, data, *args, **kw):
        before(model, data)
        real(model, data, *args, **kw)
        after(model, data)

    mujoco.mj_step = step
    try:
        yield
    finally:
        mujoco.mj_step = real


def robot_config(start, other=None, balls: int = 0) -> Config:
    robots = [RobotEntry(name="r0", alliance=Alliance.RED, control="idle", start_pose=tuple(start))]
    if other is not None:
        robots.append(
            RobotEntry(name="r1", alliance=Alliance.BLUE, control="idle", start_pose=tuple(other))
        )
    return Config(
        seed=0,
        field_file=OLD_FIELD,
        match=MatchConfig(practice_mode=True),
        fuel=FuelConfig(
            pool_size=balls, depot_count=0, chute_count=0, preload=0, out_of_bounds_margin=-1.0
        ),
        robots=tuple(robots),
    )


def _phase(phases: list[dict[str, Any]], t: float) -> dict[str, Any]:
    for p in phases:
        if t < p["for_s"] - 1e-9:
            return p
        t -= p["for_s"]
    return phases[-1]


def _point_velocity(model, data, body: int, point: np.ndarray, qvel: np.ndarray) -> np.ndarray:
    jnt = int(model.body_jntadr[body])
    if jnt < 0:
        return np.zeros(3)
    v = qvel[model.jnt_dofadr[jnt] :][:6]
    rot = data.xmat[body].reshape(3, 3)
    return v[:3] + np.cross(rot @ v[3:], point - data.xpos[body])


def remove_collider(model, name: str) -> None:
    g = model.geom(name)
    g.contype[0] = 0
    g.conaffinity[0] = 0


def run_case(case: dict[str, Any]) -> Trace:
    other = case.get("other")
    ball = case.get("ball")
    sim = Sim(robot_config(case["start"], other and other["start"], 1 if ball else 0))
    sim.reset(0)
    for name in (*case.get("without", ()), *case.get("ghost", ())):
        remove_collider(sim.model, name)
    model, data = sim.model, sim._data
    ours = "robot0"
    if ball:
        ours = "fuel0_geom"
        sim.fuel._activate_ball(data, 0, np.array(ball["pos"]), np.array(ball["vel"]))
    names = [model.geom(g).name for g in range(model.ngeom)]
    mine = np.array([n == ours or n.startswith(ours + "_") for n in names])
    quiet = np.array([n == "carpet" or (n.startswith("fuel") and not ball) for n in names])

    n = 2 if other else 1
    controls = Controls.zeros(n)
    plans = [case["phase"], *([other["phase"]] if other else [])]
    ticks = round(sum(p["for_s"] for p in case["phase"]) / 0.02)
    rows: dict[str, list] = {
        k: [] for k in ("q", "v", "u", "oq", "ou", "pre", "opre", "tq", "tv", "bp", "bv")
    }
    contacts: list[Contact] = []
    events: list[tuple[int, str, tuple]] = []
    fuel_q, fuel_v = (sim.fuel.qpos_slice(0), sim.fuel.dof_slice(0)) if ball else (None, None)
    state = {"tick": 0, "sub": 0, "v0": data.qvel.copy()}

    def before(_m, d):
        rows["pre"].append(d.qpos[:7].copy())
        rows["v"].append(d.qvel[:6].copy())
        if other:
            rows["opre"].append(d.qpos[7:14].copy())
        state["v0"] = d.qvel.copy()

    def after(m, d):
        seen: dict[tuple[str, str], Contact] = {}
        for con in d.contact[: d.ncon] if d.ncon else ():
            a, b = (int(g) for g in con.geom)
            if mine[b]:
                a, b = b, a
            if not mine[a] or mine[b] or quiet[b] or con.dist > 0.0:
                continue
            normal = np.asarray(con.frame[:3])
            va = _point_velocity(m, d, int(m.geom_bodyid[a]), con.pos, state["v0"])
            vb = _point_velocity(m, d, int(m.geom_bodyid[b]), con.pos, state["v0"])
            c = Contact(
                state["tick"],
                state["sub"],
                names[a].removeprefix("robot0_"),
                names[b],
                -float(con.dist),
                abs(float((va - vb) @ normal)),
                abs(float(normal[2])),
            )
            key = (c.ours, c.other)
            if key not in seen or c.depth > seen[key].depth:
                seen[key] = c
        contacts.extend(sorted(seen.values(), key=lambda c: -c.depth))
        rows["q"].append(d.qpos[:7].copy())
        rows["u"].append(float(sim._wrist.u[0]))
        if other:
            rows["oq"].append(d.qpos[7:14].copy())
            rows["ou"].append(float(sim._wrist.u[1]))
        if ball:
            rows["bp"].append(d.qpos[fuel_q][:3].copy())
            rows["bv"].append(d.qvel[fuel_v][:3].copy())
        state["sub"] += 1

    with every_physics_step(before, after):
        for tick in range(ticks):
            for i, plan in enumerate(plans):
                p = _phase(plan, tick * 0.02)
                controls.chassis[i] = p["v"]
                controls.wrist_cmd[i] = WRIST[p["wrist"]]
            state.update(tick=tick, sub=0)
            st = sim.step(controls)
            assert state["sub"] == SUBSTEPS_PER_TICK, (
                f"{case['id']}: {state['sub']} physics steps seen in a control tick, not "
                f"{SUBSTEPS_PER_TICK}: the hook is not watching the real physics"
            )
            rows["tq"].append(data.qpos[:7].copy())
            rows["tv"].append(float(np.linalg.norm(st.robot_vel[0, :2])))
            for e in sim.last_events:
                kind = getattr(e, "kind", None)
                if kind in ("TRENCH_STRIKE", "INTAKE_IMPACT") and e.robot == 0:
                    events.append((tick, kind, tuple(e.data)))

    def arr(k):
        return np.asarray(rows[k]) if rows[k] else None

    return Trace(
        case, arr("q"), arr("v"), arr("u"), arr("oq"), arr("ou"), arr("pre"), arr("opre"),
        arr("tq"), arr("tv"), contacts, events, arr("bp"), arr("bv"),
    )


def _world(ends_or_verts: np.ndarray, qpos: np.ndarray) -> np.ndarray:
    local = np.array(ends_or_verts, float)
    if local.ndim == 2:
        local = np.broadcast_to(local, (len(qpos), *local.shape)).copy()
    local[..., 2] -= FLOOR_TO_BODY
    return np.einsum("nij,nkj->nki", rotations(qpos[:, 3:7]), local) + qpos[:, None, :3]


def _into(points: np.ndarray, qpos: np.ndarray) -> np.ndarray:
    out = np.einsum("nji,nkj->nki", rotations(qpos[:, 3:7]), points - qpos[:, None, :3])
    out[..., 2] += FLOOR_TO_BODY
    return out


FAR = -0.2
OUTLINE_RADIUS = 0.72


def outline_depths(
    qpos: np.ndarray,
    u: np.ndarray,
    other_qpos: np.ndarray | None = None,
    other_u: np.ndarray | None = None,
    without: tuple[str, ...] = (),
) -> dict[tuple[str, str], np.ndarray]:
    """Depth of our box, roller and wheels in every solid at every pose; FAR when not near."""
    ol = outline()
    ends = _world(ol.intake_ends(u), qpos)
    verts = _world(ol.body.verts, qpos)
    rot = rotations(qpos[:, 3:7])
    out = {}
    for name, solid in solids().items():
        if name in without:
            continue
        lo, hi = solid.verts.min(axis=0)[:2], solid.verts.max(axis=0)[:2]
        gap = np.maximum(np.maximum(lo - qpos[:, :2], qpos[:, :2] - hi), 0.0)
        near = np.linalg.norm(gap, axis=1) < ol.max_reach
        for part in ("intake", "box"):
            d = np.full(len(qpos), FAR)
            if near.any():
                if part == "intake":
                    d[near] = capsule_penetration(ends[near], ol.radius, solid)
                else:
                    d[near] = solids_penetration(verts[near], ol.body, rot[near], solid)
            out[part, name] = d
        if name.startswith("bump_"):
            for k, centre in enumerate(ol.wheels):
                d = np.full(len(qpos), FAR)
                if near.any():
                    ends_k = _world(np.stack([centre, centre + [0.0, 1e-6, 0.0]]), qpos[near])
                    d[near] = capsule_penetration(ends_k, ol.wheel_radius, solid)
                out[f"wheel{k}", name] = d
    if other_qpos is not None:
        r_ends = _world(ol.intake_ends(other_u), other_qpos)
        r_rot = rotations(other_qpos[:, 3:7])
        out["intake", "robot1_box"] = capsule_penetration(
            _into(ends, other_qpos), ol.radius, ol.body
        )
        out["box", "robot1_box"] = solids_penetration(
            _into(verts, other_qpos), ol.body, np.einsum("nji,njk->nik", r_rot, rot), ol.body
        )
        out["box", "robot1_intake"] = capsule_penetration(_into(r_ends, qpos), ol.radius, ol.body)
        out["intake", "robot1_intake"] = capsules_penetration(ends, ol.radius, r_ends, ol.radius)
    return out


@dataclass(frozen=True)
class Poses:
    """Where the robots were at a run of instants, and how much time each stands for."""

    substep: np.ndarray
    t: np.ndarray
    dt: np.ndarray
    qpos: np.ndarray
    u: np.ndarray
    other_qpos: np.ndarray | None
    other_u: np.ndarray | None


@dataclass(frozen=True)
class Depths:
    """Our outline's depth in each solid. after: at the end of every substep. sampled: at every
    substep, whichever end is worse. fine: at the instants of `poses`, which hold every substep in
    which anything could touch, no more than 1 mm of relative travel apart."""

    after: dict[tuple[str, str], np.ndarray]
    sampled: dict[tuple[str, str], np.ndarray]
    poses: Poses
    fine: dict[tuple[str, str], np.ndarray]


def _turn(pre: np.ndarray, post: np.ndarray) -> np.ndarray:
    turn = 2.0 * np.arccos(np.clip(np.abs((pre[:, 3:7] * post[:, 3:7]).sum(axis=1)), 0.0, 1.0))
    return turn * OUTLINE_RADIUS


def _part_way(pre: np.ndarray, post: np.ndarray, f: np.ndarray) -> np.ndarray:
    """The simulator holds the velocity within a substep. The turn in one is under 0.05 rad, where
    a normalized blend of the quaternions is the constant rate turn to 1e-5 rad."""
    q = np.where((pre[:, 3:7] * post[:, 3:7]).sum(axis=1, keepdims=True) < 0, -1.0, 1.0)
    end = np.hstack([post[:, :3], post[:, 3:7] * q])
    out = pre[:, :7] + f[:, None] * (end - pre[:, :7])
    out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
    return out


def travel(tr: Trace) -> np.ndarray:
    """The furthest any point of our outline moves in each substep, relative to every body."""
    step, turn = tr.qpos[:, :3] - tr.pre_qpos[:, :3], _turn(tr.pre_qpos, tr.qpos)
    out = np.linalg.norm(step, axis=1) + turn
    if tr.other_qpos is not None:
        o_step = tr.other_qpos[:, :3] - tr.pre_other_qpos[:, :3]
        o_turn = _turn(tr.pre_other_qpos, tr.other_qpos)
        paired = np.linalg.norm(step - o_step, axis=1) + turn + o_turn
        out = np.maximum(out, paired)
    return out


def poses_between(tr: Trace, substeps: np.ndarray, apart_m: float = SAMPLE_M) -> Poses:
    """Poses of both robots through the given substeps, no more relative travel than that apart.
    The simulator moves the intake, and puts a robot back, only between ticks, so the first
    substep of a tick is also sampled at its start."""
    n = np.maximum(np.ceil(travel(tr)[substeps] / apart_m).astype(int), 1)
    opening = (substeps % SUBSTEPS_PER_TICK == 0).astype(int)
    i = np.repeat(substeps, n + opening)
    count = np.repeat(n, n + opening)
    first = np.repeat(np.cumsum(n + opening) - (n + opening), n + opening)
    j = np.arange(len(i)) - first + 1 - np.repeat(opening, n + opening)
    f = j / count
    other = tr.other_qpos is not None
    return Poses(
        substep=i,
        t=(i + f) * SUBSTEP_S,
        dt=np.where(j == 0, 0.0, SUBSTEP_S / count),
        qpos=_part_way(tr.pre_qpos[i], tr.qpos[i], f),
        u=tr.u[i],
        other_qpos=_part_way(tr.pre_other_qpos[i], tr.other_qpos[i], f) if other else None,
        other_u=tr.other_u[i] if other else None,
    )


def measure(tr: Trace) -> Depths:
    without = tuple(tr.case.get("without", ()))
    after = outline_depths(tr.qpos, tr.u, tr.other_qpos, tr.other_u, without)
    k = np.arange(0, len(tr.qpos), SUBSTEPS_PER_TICK)
    other = tr.other_qpos is not None
    fresh = outline_depths(
        tr.pre_qpos[k],
        tr.u[k],
        tr.pre_other_qpos[k] if other else None,
        tr.other_u[k] if other else None,
        without,
    )
    moved = travel(tr)
    close = np.zeros(len(tr.qpos), bool)
    sampled = {}
    for key, end in after.items():
        start = np.empty_like(end)
        start[1:] = end[:-1]
        start[k] = fresh[key]
        sampled[key] = np.maximum(start, end)
        # Nothing between the two ends of a substep is deeper than this.
        close |= (start + end + moved) / 2.0 > 0.0
    poses = poses_between(tr, np.flatnonzero(close))
    fine = outline_depths(poses.qpos, poses.u, poses.other_qpos, poses.other_u, without)
    return Depths(after, sampled, poses, fine)


@dataclass(frozen=True)
class Crossing:
    """How deep something stood in something else, at instants t that stand for dt each."""

    t: np.ndarray
    dt: np.ndarray
    depth: np.ndarray

    def stats(self) -> dict[str, float]:
        if not len(self.t) or self.depth.max() <= 0.0:
            return {"peak_mm": 0.0, "at_s": 0.0} | {
                f"{what}_over_{mm}_mm": 0
                for mm in (12, 25)
                for what in ("total_ms", "longest_ms", "dips")
            }
        k = int(self.depth.argmax())
        out = {"peak_mm": self.depth[k] * 1000.0, "at_s": float(self.t[k])}
        for mm in (12, 25):
            runs = self.stretches(mm / 1000.0)
            out[f"total_ms_over_{mm}_mm"] = 1000.0 * sum(runs)
            out[f"longest_ms_over_{mm}_mm"] = 1000.0 * max(runs, default=0.0)
            out[f"dips_over_{mm}_mm"] = len(runs)
        return out

    def stretches(self, limit: float) -> list[float]:
        """Length in seconds of each separate time spent deeper than the limit."""
        over = self.depth > limit
        apart = np.diff(self.t, prepend=-1.0) > 1.5 * SUBSTEP_S
        starts = over & (apart | ~np.concatenate([[False], over[:-1]]))
        which = np.cumsum(starts)[over]
        return np.bincount(which, self.dt[over])[1:].tolist() if len(which) else []


def contact_depths(tr: Trace) -> dict[tuple[str, str], np.ndarray]:
    out: dict[tuple[str, str], np.ndarray] = {}
    for c in tr.contacts:
        key = (c.ours, _solid_of(c.other))
        out.setdefault(key, np.zeros(len(tr.u)))
        i = tr.index(c)
        out[key][i] = max(out[key][i], c.depth)
    return out


def _solid_of(geom: str) -> str:
    return geom.rsplit("_ramp", 1)[0].removesuffix("_crest")


def is_ceiling(key: tuple[str, str]) -> bool:
    return key[0] == "intake" and key[1].endswith("_ceiling")


@cache
def _cases() -> dict[str, dict[str, Any]]:
    cases = load("collision_v1.toml")["case"]
    by_id = {c["id"]: c for c in cases}
    assert len(by_id) == len(cases), "two collision cases share an id"
    return by_id


def case_ids(kind: str | None = None) -> list[str]:
    return [i for i, c in _cases().items() if kind is None or c["kind"] == kind]


def case(case_id: str) -> dict[str, Any]:
    return _cases()[case_id]


@cache
def trace(case_id: str) -> Trace:
    return run_case(case(case_id))


@cache
def depths(case_id: str) -> Depths:
    return measure(trace(case_id))


def nose_to_travel_deg(tr: Trace, i: int) -> float:
    """Angle between the nose and the way the robot is moving at substep i, 0 to 180."""
    w, x, y, z = tr.pre_qpos[i, 3:7]
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    vx, vy = tr.pre_qvel[i, :2]
    off = math.degrees(math.atan2(vy, vx) - yaw)
    return abs((off + 180.0) % 360.0 - 180.0)


def up_z(qpos: np.ndarray) -> np.ndarray:
    return 1.0 - 2.0 * (qpos[:, 4] ** 2 + qpos[:, 5] ** 2)


def under_ceiling(qpos: np.ndarray, u: np.ndarray, slab: str) -> np.ndarray:
    """How far the roller reaches under a trench slab in plan, whatever its height."""
    ends = _world(outline().intake_ends(u), qpos)
    solid = solids()[slab]
    ends[..., 2] = solid.verts[:, 2].mean()
    return capsule_penetration(ends, outline().radius, solid)


def outline_crossings(case_id: str) -> dict[tuple[str, str], Crossing]:
    d = depths(case_id)
    return {k: Crossing(d.poses.t, d.poses.dt, v) for k, v in d.fine.items() if not is_ceiling(k)}


def contact_crossings(case_id: str) -> dict[tuple[str, str], Crossing]:
    """MuJoCo finds its contacts at the pose a substep starts from."""
    tr = trace(case_id)
    t = np.arange(len(tr.u)) * SUBSTEP_S
    dt = np.full(len(t), SUBSTEP_S)
    return {k: Crossing(t, dt, v) for k, v in contact_depths(tr).items()}


def deepest_of(crossings: dict[tuple[str, str], Crossing]) -> tuple[Crossing, tuple[str, str]]:
    """The deepest crossing at every instant, whichever pair it is, and the pair that went
    deepest. All of them must share their instants."""
    worst = max(crossings, key=lambda k: crossings[k].depth.max(initial=-1.0))
    c = crossings[worst]
    depth = np.max([x.depth for x in crossings.values()], axis=0)
    return Crossing(c.t, c.dt, depth), worst
