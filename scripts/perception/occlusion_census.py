"""Occlusion census: how often, and for how long, is another robot actually visible?

Rolls out plausible 6-robot match configurations kinematically, then for every
(observer camera, target robot) pair measures the visible fraction of the target's
BUMPER BAND and of its FULL SILHOUETTE, attributing every lost sample to the thing
that took it (another robot / BUMP / trench / hub / tower / outside FOV).

Occluder geometry is read out of the real MJCF (``core.model.build_mjcf``) so the BUMP
wedges, trench legs and hub footprints are the same boxes physics uses. Visibility is
then evaluated analytically (ray vs oriented box) because ``mj_ray`` is O(ngeom) and
this needs ~10^8 rays.

    uv run python scripts/perception/occlusion_census.py --rollouts 24 --out /tmp/census.json
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from pwrdrive.config.models import Alliance, Config, ControlSource, RobotEntry
from pwrdrive.core.model import build_mjcf

# --- target geometry (config.models.RobotParams) --------------------------------------
HALF = 0.4572          # bumper footprint half-extent, m
BODY_TOP = 0.50        # superstructure box top, m
BAND_LO = 0.0635       # BUMPER ZONE low, m
BAND_HI = 0.14605      # BUMPER ZONE high, m
VMAX = 4.4             # m/s, measured peak (docs/swerve_envelope_calibration.md)

FIELD_L, FIELD_W = 16.5410, 8.0690
HUB = {"blue": (4.6256, 4.0345), "red": (11.9154, 4.0345)}
LINE_X = {"blue": 4.6256, "red": 11.9154}
LINE_HALF = 0.62                       # blocked x-band around a structure line
CORRIDOR_Y = (0.7504, 2.4000, 5.6690, 7.3873)   # trench, bump, bump, trench
PICKUP = {
    "blue": [(0.95, 5.965), (0.80, 0.85), (1.6, 3.0), (2.4, 6.8)],
    "red": [(15.60, 2.104), (15.75, 7.22), (14.9, 5.1), (14.1, 1.3)],
}

# --- sampling grid on the target's four vertical faces --------------------------------
N_PERIM = 24                                    # samples around the 4-face perimeter
BAND_Z = (0.0785, 0.1048, 0.1310)               # 3 rows inside the BUMPER ZONE
SIL_Z = tuple(0.025 + 0.05 * i for i in range(10))  # 10 rows over [0, 0.50]


@dataclass(frozen=True)
class CamSpec:
    name: str
    x: float
    y: float
    z: float          # metres above carpet
    yaw: float        # rad, robot frame, CCW from +x
    pitch: float      # rad, positive = nose down
    t_left: float     # tan of the half-angle toward +lateral
    t_right: float
    t_up: float
    t_down: float


# Frozen copies of the two mount tables. Inlined deliberately: render/cameras.py and
# belief/sensor.py are both under active edit, and this census must stay reproducible.
# (name, x, y, z above carpet, yaw_deg, pitch_deg)
OV2311_4 = (
    ("front_left", 0.0813, 0.324, 0.4747, 45.0, 0.0),
    ("front_right", 0.136, -0.324, 0.4937, -52.904, 0.0),
    ("rear_left", -0.0813, 0.324, 0.2527, 135.0, 0.0),
    ("rear_right", -0.297, -0.297, 0.2527, -135.0, 0.0),
)
AR0234_5 = (   # belief/sensor.py PROPOSED_MOUNTS, z converted to carpet-relative (-0.15)
    ("front_left", 0.0813, 0.324, 0.49, 15.9, 15.0),
    ("front_right", 0.136, -0.324, 0.33, -29.7, 15.0),
    ("rear_left", -0.0813, 0.324, 0.475, 114.6, 10.0),
    ("rear_right", -0.297, -0.297, 0.253, -88.5, 10.0),
    ("rear_left_out", -0.340, 0.260, 0.38, 202.6, 10.0),
)


def _rig(table, hfov_deg: float, vfov_deg: float,
         z_override: float | None = None) -> list[CamSpec]:
    th, tv = math.tan(math.radians(hfov_deg / 2)), math.tan(math.radians(vfov_deg / 2))
    return [
        CamSpec(n, x, y, z if z_override is None else z_override,
                math.radians(yaw), math.radians(pitch), th, th, tv, tv)
        for n, x, y, z, yaw, pitch in table
    ]


def as_built_4() -> list[CamSpec]:
    """Four OV2311s: 800x600 at fy=455.2 -> 82.9 deg H x 66.8 deg V, pitch 0."""
    return _rig(OV2311_4, 82.9, 66.8)


def proposed_5(hfov_deg: float = 98.0, vfov_deg: float = 70.0,
               z_override: float | None = None) -> list[CamSpec]:
    return _rig(AR0234_5, hfov_deg, vfov_deg, z_override)


# --- static occluders -----------------------------------------------------------------
_KIND_PREFIX = (
    ("bump", "bump"), ("trench", "trench"), ("hub", "hub"), ("tower", "tower"),
    ("outpost", "tower"), ("depot", "depot"), ("guardrail", "wall"),
    ("alliance_wall", "wall"),
)


def _kind(name: str) -> str:
    for pre, k in _KIND_PREFIX:
        if name.startswith(pre):
            return k
    return "other"


@dataclass
class Boxes:
    """A batch of oriented boxes: centres, world<-local rotations, half-extents."""

    c: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    R: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))
    h: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    kind: list[str] = field(default_factory=list)
    radius: np.ndarray = field(default_factory=lambda: np.zeros(0))


def static_occluders() -> Boxes:
    robots = tuple(
        RobotEntry(name=f"robot{i}", alliance=Alliance.BLUE if i < 3 else Alliance.RED,
                   control=ControlSource.IDLE, cameras=(i == 0))
        for i in range(6)
    )
    m = mujoco.MjModel.from_xml_string(build_mjcf(Config(robots=robots)))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cs, Rs, hs, kinds = [], [], [], []
    for g in range(m.ngeom):
        if int(m.geom_type[g]) != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name.startswith("robot"):
            continue
        half = m.geom_size[g].copy()
        pos = d.geom_xpos[g].copy()
        rot = d.geom_xmat[g].reshape(3, 3).copy()
        if pos[2] + float(np.abs(rot[2]) @ half) < BAND_LO:
            continue  # cannot occlude even the bottom of a bumper band
        cs.append(pos)
        Rs.append(rot)
        hs.append(half)
        kinds.append(_kind(name))
    c, R, h = np.array(cs), np.array(Rs), np.array(hs)
    return Boxes(c, R, h, kinds, np.linalg.norm(h, axis=1))


def robot_boxes(poses: np.ndarray, top: float = BODY_TOP) -> Boxes:
    """poses: (n, 3) world (x, y, yaw). Occluder box = bumper footprint x [0, ``top``].

    ``top = BODY_TOP`` treats every robot as a solid 0.5 m block; ``top = BAND_HI``
    treats the superstructure as fully see-through. The truth is between: FRC
    superstructures are open frame, bumpers are not.
    """
    n = poses.shape[0]
    c = np.column_stack([poses[:, 0], poses[:, 1], np.full(n, top / 2)])
    ca, sa = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    R = np.zeros((n, 3, 3))
    R[:, 0, 0], R[:, 0, 1] = ca, -sa
    R[:, 1, 0], R[:, 1, 1] = sa, ca
    R[:, 2, 2] = 1.0
    h = np.tile([HALF, HALF, top / 2], (n, 1))
    return Boxes(c, R, h, ["robot"] * n,
                 np.full(n, float(np.linalg.norm([HALF, HALF, top / 2]))))


# --- ray / box intersection -----------------------------------------------------------
def first_hit(origin: np.ndarray, seg: np.ndarray, boxes: Boxes,
              idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest box hit along each segment ``origin -> origin + seg``.

    Returns (t of nearest hit in [0,1] or inf, box index or -1) for each of the N rays.
    """
    n = seg.shape[0]
    best_t = np.full(n, np.inf)
    best_i = np.full(n, -1, dtype=np.int32)
    eps = 1e-4
    for b in idx:
        R, c, h = boxes.R[b], boxes.c[b], boxes.h[b]
        o = (origin - c) @ R
        dl = seg @ R
        safe = np.where(np.abs(dl) < 1e-12, 1e-12, dl)
        t1 = (-h - o) / safe
        t2 = (h - o) / safe
        tlo = np.minimum(t1, t2).max(axis=1)
        thi = np.maximum(t1, t2).min(axis=1)
        # A ray parallel to a slab and outside it never hits.
        par = np.abs(dl) < 1e-12
        outside = par & (np.abs(o) > h)
        hit = (thi >= np.maximum(tlo, 0.0)) & (tlo < 1.0 - 1e-3) & (thi > eps)
        hit &= ~outside.any(axis=1)
        t = np.where(tlo > eps, tlo, 0.0)
        upd = hit & (t < best_t)
        best_t = np.where(upd, t, best_t)
        best_i = np.where(upd, b, best_i)
    return best_t, best_i


def broadphase(origin: np.ndarray, target_c: np.ndarray, boxes: Boxes,
               pad: float) -> np.ndarray:
    """Box indices whose bounding sphere is within ``pad`` of the observer->target line."""
    seg = target_c - origin
    L2 = float(seg @ seg)
    if L2 < 1e-9:
        return np.zeros(0, dtype=np.int32)
    w = boxes.c - origin
    t = np.clip((w @ seg) / L2, 0.0, 1.0)
    d = np.linalg.norm(w - t[:, None] * seg, axis=1)
    return np.flatnonzero(d < boxes.radius + pad).astype(np.int32)


# --- surface sampling -----------------------------------------------------------------
def _perimeter() -> tuple[np.ndarray, np.ndarray]:
    """(local xy, outward normal xy) for N_PERIM points around the 4 vertical faces."""
    per_face = N_PERIM // 4
    u = (np.arange(per_face) + 0.5) / per_face * 2.0 * HALF - HALF
    pts, nrm = [], []
    for sx, sy, nx, ny in ((1, 0, 1, 0), (0, 1, 0, 1), (-1, 0, -1, 0), (0, -1, 0, -1)):
        if sx:
            pts.append(np.column_stack([np.full(per_face, sx * HALF), u]))
        else:
            pts.append(np.column_stack([u, np.full(per_face, sy * HALF)]))
        nrm.append(np.tile([nx, ny], (per_face, 1)))
    return np.vstack(pts), np.vstack(nrm)


_PERIM_XY, _PERIM_N = _perimeter()
_ROWS = np.array(BAND_Z + SIL_Z)
_IS_BAND = np.array([True] * len(BAND_Z) + [False] * len(SIL_Z))
_IS_SIL = ~_IS_BAND


def target_samples(pose: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World sample points on a target's four faces, their outward normals, and a
    boolean marking the BUMPER-BAND rows. Shape (N_PERIM * nrows, ...)."""
    ca, sa = math.cos(pose[2]), math.sin(pose[2])
    wx = pose[0] + _PERIM_XY[:, 0] * ca - _PERIM_XY[:, 1] * sa
    wy = pose[1] + _PERIM_XY[:, 0] * sa + _PERIM_XY[:, 1] * ca
    nx = _PERIM_N[:, 0] * ca - _PERIM_N[:, 1] * sa
    ny = _PERIM_N[:, 0] * sa + _PERIM_N[:, 1] * ca
    k = _ROWS.size
    P = np.empty((N_PERIM * k, 3))
    P[:, 0] = np.tile(wx, k)
    P[:, 1] = np.tile(wy, k)
    P[:, 2] = np.repeat(_ROWS, N_PERIM)
    N = np.column_stack([np.tile(nx, k), np.tile(ny, k)])
    return P, N, np.repeat(_IS_BAND, N_PERIM)


_SAMPLE_BAND = np.repeat(_IS_BAND, N_PERIM)
_SAMPLE_SIL = ~_SAMPLE_BAND


def camera_world(pose: np.ndarray, cam: CamSpec) -> tuple[np.ndarray, np.ndarray]:
    """(world position, 3x3 basis [right, up, forward]) for one camera on one robot."""
    ca, sa = math.cos(pose[2]), math.sin(pose[2])
    pos = np.array([pose[0] + cam.x * ca - cam.y * sa,
                    pose[1] + cam.x * sa + cam.y * ca,
                    cam.z])
    yaw = pose[2] + cam.yaw
    cp, sp = math.cos(cam.pitch), math.sin(cam.pitch)
    f = np.array([math.cos(yaw) * cp, math.sin(yaw) * cp, -sp])
    right = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    up = np.cross(right, f)
    return pos, np.column_stack([right, up, f])


CAUSES = ("visible", "fov", "self", "robot", "bump", "trench", "hub", "tower",
          "wall", "depot", "other")
_CAUSE_IX = {c: i for i, c in enumerate(CAUSES)}


def pair_visibility(ego_pose, tgt_pose, cam, statics, rboxes, ego_i, tgt_i):
    """Per-sample outcome for one (camera, target) pair.

    Returns (band_visible_fraction, silhouette_visible_fraction, cause_counts_band),
    where the fractions are over the samples that FACE the camera (a convex box hides
    its own far faces; those are counted separately as ``self``).
    """
    origin, basis = camera_world(ego_pose, cam)
    P, N, is_band = target_samples(tgt_pose)
    v = P - origin
    facing = (v[:, 0] * N[:, 0] + v[:, 1] * N[:, 1]) < 0.0

    counts = np.zeros(len(CAUSES), dtype=np.int64)
    counts[_CAUSE_IX["self"]] = int((~facing & is_band).sum())
    n_band_face = int((facing & is_band).sum())
    n_sil_face = int((facing & _SAMPLE_SIL).sum())
    if n_band_face == 0:
        return 0.0, 0.0, counts

    loc = v @ basis
    fwd = loc[:, 2]
    ok = facing & (fwd > 1e-6)
    xn = np.divide(loc[:, 0], np.where(fwd > 1e-6, fwd, 1.0))
    yn = np.divide(loc[:, 1], np.where(fwd > 1e-6, fwd, 1.0))
    # Image +u is the camera's right; a point to the camera's LEFT has xn < 0.
    in_fov = ok & (xn <= cam.t_right) & (xn >= -cam.t_left) \
        & (yn <= cam.t_up) & (yn >= -cam.t_down)

    counts[_CAUSE_IX["fov"]] = int((facing & ~in_fov & is_band).sum())

    sel = np.flatnonzero(in_fov)
    if sel.size == 0:
        return 0.0, 0.0, counts

    others = np.array([i for i in range(rboxes.c.shape[0]) if i not in (ego_i, tgt_i)],
                      dtype=np.int32)
    s_idx = broadphase(origin, tgt_pose_c(tgt_pose), statics, 0.9)
    r_idx = broadphase(origin, tgt_pose_c(tgt_pose), rboxes, 0.9)
    r_idx = np.array([i for i in r_idx if i in others], dtype=np.int32)

    seg = v[sel]
    ts, is_ = first_hit(origin, seg, statics, s_idx)
    tr, ir = first_hit(origin, seg, rboxes, r_idx)
    use_r = tr < ts
    blocked = np.isfinite(np.minimum(ts, tr))

    band_sel = is_band[sel]
    for j in np.flatnonzero(blocked & band_sel):
        k = "robot" if use_r[j] else statics.kind[int(is_[j])]
        counts[_CAUSE_IX[k]] += 1
    counts[_CAUSE_IX["visible"]] = int((~blocked & band_sel).sum())

    band_vis = counts[_CAUSE_IX["visible"]] / n_band_face
    sil_vis = int((~blocked & _SAMPLE_SIL[sel]).sum()) / max(n_sil_face, 1)
    return float(band_vis), float(sil_vis), counts


def tgt_pose_c(pose: np.ndarray) -> np.ndarray:
    return np.array([pose[0], pose[1], 0.25])


def keepouts(statics: Boxes) -> np.ndarray:
    """xy AABBs a robot cannot occupy: tall enough to block, low enough not to be
    driven under. The BUMP (0.165 m) is drivable-over; the trench ceiling (underside
    0.565 m) is drivable-under; the legs, hubs and towers are not."""
    out = []
    for i in range(statics.c.shape[0]):
        ext = np.abs(statics.R[i]) @ statics.h[i]
        lo, hi = statics.c[i, 2] - ext[2], statics.c[i, 2] + ext[2]
        if hi > 0.30 and lo < 0.45:
            out.append([statics.c[i, 0] - ext[0], statics.c[i, 1] - ext[1],
                        statics.c[i, 0] + ext[0], statics.c[i, 1] + ext[1]])
    return np.array(out)


def _push_out(p: np.ndarray, ko: np.ndarray, margin: float = 0.47) -> None:
    for x0, y0, x1, y1 in ko:
        dx0, dx1 = p[0] - (x0 - margin), (x1 + margin) - p[0]
        dy0, dy1 = p[1] - (y0 - margin), (y1 + margin) - p[1]
        if dx0 <= 0 or dx1 <= 0 or dy0 <= 0 or dy1 <= 0:
            continue
        k = int(np.argmin([dx0, dx1, dy0, dy1]))
        p[0] -= dx0 if k == 0 else 0.0
        p[0] += dx1 if k == 1 else 0.0
        p[1] -= dy0 if k == 2 else 0.0
        p[1] += dy1 if k == 3 else 0.0


# --- scenario generation --------------------------------------------------------------
def _route(p: np.ndarray, goal: np.ndarray, rng) -> list[np.ndarray]:
    """Waypoints from p to goal, forced through a BUMP/trench corridor when the path
    crosses a structure line (the line is solid between corridors)."""
    wps: list[np.ndarray] = []
    cur = p.copy()
    for lx in sorted(LINE_X.values(), key=lambda v: abs(v - p[0])):
        if (cur[0] < lx - LINE_HALF) != (goal[0] < lx - LINE_HALF) and \
           (cur[0] < lx) != (goal[0] < lx):
            cy = min(CORRIDOR_Y, key=lambda y: abs(y - 0.5 * (cur[1] + goal[1]))
                     if rng.random() < 0.75 else rng.random())
            side = -1.0 if goal[0] > lx else 1.0
            wps.append(np.array([lx - side * 1.25, cy]))
            wps.append(np.array([lx + side * 1.25, cy]))
            cur = wps[-1]
    wps.append(goal)
    return wps


def rollout(rng, seconds: float, dt: float, ko: np.ndarray) -> np.ndarray:
    """Kinematic 6-robot rollout. Returns (n_steps, 6, 3) world (x, y, yaw)."""
    alliances = ["blue"] * 3 + ["red"] * 3
    roles = []
    for a in ("blue", "red"):
        r = rng.choice([["cycle", "cycle", "defend"], ["cycle", "cycle", "cycle"],
                        ["cycle", "defend", "pin"], ["cycle", "cycle", "pin"]],
                       p=[0.4, 0.2, 0.2, 0.2])
        roles.extend(list(r))
        del a
    pos = np.zeros((6, 2))
    for i in range(6):
        side = 1.5 + 2.0 * rng.random() if alliances[i] == "blue" else \
            FIELD_L - 1.5 - 2.0 * rng.random()
        pos[i] = [side, 0.8 + rng.random() * (FIELD_W - 1.6)]
    vel = np.zeros((6, 2))
    yaw = rng.uniform(-math.pi, math.pi, 6)
    wps: list[list[np.ndarray]] = [[] for _ in range(6)]
    marks = [rng.integers(0, 3) for _ in range(6)]
    n = int(seconds / dt)
    out = np.zeros((n, 6, 3))
    for step in range(n):
        for i in range(6):
            a, role = alliances[i], roles[i]
            opp = [j for j in range(6) if alliances[j] != a]
            if role in ("defend", "pin"):
                t = opp[marks[i] % 3]
                if role == "pin":
                    d = pos[i] - pos[t]
                    nrm = np.linalg.norm(d) or 1.0
                    goal = pos[t] + d / nrm * 0.98
                else:
                    hb = np.array(HUB["red" if a == "blue" else "blue"])
                    d = hb - pos[t]
                    nrm = np.linalg.norm(d) or 1.0
                    goal = pos[t] + d / nrm * (1.1 + 0.5 * rng.random())
                wps[i] = [goal]
            elif not wps[i]:
                if rng.random() < 0.5:
                    hb = np.array(HUB[a])
                    ang = rng.uniform(-math.pi, math.pi)
                    rad = 1.25 + 0.6 * rng.random()
                    goal = hb + np.array([math.cos(ang), math.sin(ang)]) * rad
                else:
                    goal = np.array(PICKUP[a][rng.integers(0, len(PICKUP[a]))])
                goal = np.clip(goal, [0.65, 0.65], [FIELD_L - 0.65, FIELD_W - 0.65])
                wps[i] = _route(pos[i], goal, rng)
            tgt = wps[i][0]
            d = tgt - pos[i]
            dist = float(np.linalg.norm(d))
            if dist < 0.35:
                wps[i].pop(0)
                if role == "cycle" and rng.random() < 0.3:
                    vel[i] *= 0.2
                continue
            want = d / dist * min(VMAX, 1.9 * dist + 0.6)
            dv = want - vel[i]
            m = float(np.linalg.norm(dv))
            if m > 8.0 * dt:
                dv *= 8.0 * dt / m
            vel[i] += dv
        pos += vel * dt
        # separation + static keep-out
        for _ in range(3):
            for i in range(6):
                for j in range(i + 1, 6):
                    d = pos[j] - pos[i]
                    dist = float(np.linalg.norm(d)) or 1e-6
                    if dist < 0.94:
                        push = (0.94 - dist) / 2.0 * d / dist
                        pos[i] -= push
                        pos[j] += push
            for i in range(6):
                for hx, hy in HUB.values():
                    d = pos[i] - np.array([hx, hy])
                    dist = float(np.linalg.norm(d)) or 1e-6
                    if dist < 1.30:
                        pos[i] += (1.30 - dist) * d / dist
                _push_out(pos[i], ko)
        pos[:, 0] = np.clip(pos[:, 0], 0.55, FIELD_L - 0.55)
        pos[:, 1] = np.clip(pos[:, 1], 0.55, FIELD_W - 0.55)
        for i in range(6):
            sp = float(np.linalg.norm(vel[i]))
            want_yaw = math.atan2(vel[i, 1], vel[i, 0]) if sp > 0.35 else yaw[i]
            e = (want_yaw - yaw[i] + math.pi) % (2 * math.pi) - math.pi
            yaw[i] += max(-4.0 * dt, min(4.0 * dt, e))
        out[step, :, :2] = pos
        out[step, :, 2] = yaw
    return out


# --- census ---------------------------------------------------------------------------
EGOS = tuple(range(6))
CONTEXTS = ("open", "near_hub", "on_bump", "in_trench", "pinned")
BUMP_XY = [(x, y) for x in LINE_X.values() for y in (2.4000, 5.6690)]
TRENCH_XY = [(x, y) for x in LINE_X.values() for y in (0.7504, 7.3873)]


def context(tgt_xy: np.ndarray, rng_m: float) -> int:
    """Where the TARGET is: the archetypes the census has to cover."""
    if rng_m < 1.2:
        return 4
    for cx, cy in BUMP_XY:
        if abs(tgt_xy[0] - cx) < 0.95 and abs(tgt_xy[1] - cy) < 1.25:
            return 2
    for cx, cy in TRENCH_XY:
        if abs(tgt_xy[0] - cx) < 0.95 and abs(tgt_xy[1] - cy) < 0.95:
            return 3
    for hx, hy in HUB.values():
        if math.hypot(tgt_xy[0] - hx, tgt_xy[1] - hy) < 2.4:
            return 1
    return 0


RANGE_BINS = (0.0, 1.5, 3.0, 5.0, 8.0, 99.0)
RANGE_LABEL = ("<1.5 m", "1.5-3 m", "3-5 m", "5-8 m", ">8 m")


def _pair_cause(pair: np.ndarray) -> int:
    """Why this target is not fully seen, pooled over the whole camera ring.

    Samples the ring never points at are charged to ``fov`` ONLY when no camera has the
    band in frame at all -- otherwise a 5-camera ring would always read as an FOV
    failure simply because four cameras face elsewhere.
    """
    in_frame = pair.sum() - pair[_CAUSE_IX["self"]] - pair[_CAUSE_IX["fov"]]
    if in_frame == 0:
        return _CAUSE_IX["fov"]
    phys = pair.copy()
    phys[_CAUSE_IX["fov"]] = 0
    phys[_CAUSE_IX["self"]] = 0
    return int(np.argmax(phys))


def run(rig: list[CamSpec], poses_all: list[np.ndarray], statics: Boxes,
        stride: int = 1, egos=EGOS, robot_top: float = BODY_TOP):
    recs = []
    cause_tot = np.zeros(len(CAUSES), dtype=np.int64)
    for rid, poses in enumerate(poses_all):
        for fi in range(0, poses.shape[0], stride):
            P = poses[fi]
            rb = robot_boxes(P, robot_top)
            for e in egos:
                for t in range(6):
                    if t == e:
                        continue
                    rng_m = float(np.linalg.norm(P[t, :2] - P[e, :2]))
                    bb = sb = 0.0
                    ncam = 0
                    pair = np.zeros(len(CAUSES), dtype=np.int64)
                    for cam in rig:
                        b, s, c = pair_visibility(P[e], P[t], cam, statics, rb, e, t)
                        cause_tot += c
                        pair += c
                        if b > bb:
                            bb = b
                        if s > sb:
                            sb = s
                        if b > 0:
                            ncam += 1
                    recs.append((rid, fi, e, t, rng_m, bb, sb, ncam,
                                 _pair_cause(pair), context(P[t, :2], rng_m)))
    dt = np.dtype([("rid", "i4"), ("f", "i4"), ("e", "i1"), ("t", "i1"),
                   ("r", "f4"), ("band", "f4"), ("sil", "f4"), ("ncam", "i1"),
                   ("cause", "i1"), ("ctx", "i1")])
    return np.array(recs, dtype=dt), cause_tot


def episodes(rec: np.ndarray, dt: float, stride: int,
             field_name: str = "band", max_range: float | None = None) -> np.ndarray:
    """Durations (s) of maximal runs where ``field_name`` is 0 in every camera.

    With ``max_range``, frames beyond that range END an episode, so the returned
    durations are the time a tracker must coast on a target it could plausibly be
    tracking. That makes them a LOWER bound (a pair that stays blind while drifting
    past the cut is split)."""
    out = []
    order = np.lexsort((rec["f"], rec["t"], rec["e"], rec["rid"]))
    r = rec[order]
    key = np.column_stack([r["rid"], r["e"], r["t"]])
    starts = np.flatnonzero(np.r_[True, (key[1:] != key[:-1]).any(axis=1)])
    for a, b in zip(starts, np.r_[starts[1:], len(r)], strict=True):
        blind = r[field_name][a:b] == 0.0
        if max_range is not None:
            blind &= r["r"][a:b] <= max_range
        run_len = 0
        for v in blind:
            if v:
                run_len += 1
            elif run_len:
                out.append(run_len * dt * stride)
                run_len = 0
        if run_len:
            out.append(run_len * dt * stride)
    return np.array(out)


def _ep_line(ep, tag, denom_s):
    if not ep.size:
        print(f"  {tag}: none")
        return {}
    qs = np.percentile(ep, [50, 75, 90, 95, 99])
    print(f"  {tag}: n={ep.size}  median {qs[0]:.2f} s  p75 {qs[1]:.2f}  p90 {qs[2]:.2f}  "
          f"p95 {qs[3]:.2f}  p99 {qs[4]:.2f}  max {ep.max():.2f} s")
    frac = "  ".join(f">{t}s {(ep > t).mean():.1%}" for t in (0.25, 0.5, 1.0, 2.0, 4.0))
    share = "  ".join(f">{t}s {ep[ep > t].sum() / ep.sum():.0%}" for t in (0.5, 1.0, 2.0))
    print(f"      P(duration): {frac}")
    print(f"      share of total blind TIME spent in episodes {share}")
    print(f"      blind time / observed time = {ep.sum() / denom_s:.3f}")
    return {"n": int(ep.size), "p50": float(qs[0]), "p90": float(qs[2]),
            "max": float(ep.max()), "gt1s": float((ep > 1.0).mean())}


def summarize(rec, cause, label, dt, stride, full_thresh=0.95):
    n = len(rec)
    obs_s = n * dt * stride
    full = rec["band"] >= full_thresh
    part = (rec["band"] > 0) & ~full
    none = rec["band"] == 0
    sil_none = rec["sil"] == 0
    rescue = none & (rec["sil"] > 0.10)
    print(f"\n{'=' * 78}\n{label}\n  n = {n} (observer, target, frame) triples"
          f"\n{'=' * 78}")
    print(f"  (i)   band FULLY visible (>={full_thresh:.0%}) in >=1 camera : {full.mean():7.2%}")
    print(f"  (ii)  band PARTIALLY visible only                     : {part.mean():7.2%}")
    print(f"  (iii) band INVISIBLE in all cameras                    : {none.mean():7.2%}")
    print(f"        band >=25% in some camera                       : "
          f"{(rec['band'] >= 0.25).mean():7.2%}")
    print(f"        band >=50% in some camera                       : "
          f"{(rec['band'] >= 0.50).mean():7.2%}")
    print(f"        silhouette invisible in all cameras             : {sil_none.mean():7.2%}")
    print(f"        band blind BUT silhouette >10% visible          : {rescue.mean():7.2%}"
          f"  = {rescue.sum() / max(none.sum(), 1):.1%} of band-blind frames")
    print(f"        median / mean best-camera band fraction         : "
          f"{np.median(rec['band']):.3f} / {rec['band'].mean():.3f}")
    print(f"        median / mean best-camera silhouette fraction   : "
          f"{np.median(rec['sil']):.3f} / {rec['sil'].mean():.3f}")
    print(f"        band visible in >=2 cameras at once             : "
          f"{(rec['ncam'] >= 2).mean():7.2%}")

    print("\n  by range (band px height at 1920x1200/98deg fx=834: 0.083*834/r):")
    print(f"    {'bin':<9} {'n':>7} {'full':>7} {'part':>7} {'blind':>7} "
          f"{'sil-blind':>10} {'rescue':>8} {'medband':>8} {'medsil':>7} {'band px':>8}")
    for i in range(len(RANGE_LABEL)):
        msk = (rec["r"] >= RANGE_BINS[i]) & (rec["r"] < RANGE_BINS[i + 1])
        if not msk.any():
            continue
        s = rec[msk]
        f_ = (s["band"] >= full_thresh).mean()
        p_ = ((s["band"] > 0) & (s["band"] < full_thresh)).mean()
        n_ = (s["band"] == 0).mean()
        sb = (s["sil"] == 0).mean()
        rs = ((s["band"] == 0) & (s["sil"] > 0.10)).sum() / max((s["band"] == 0).sum(), 1)
        px = 0.0825 * 834.5 / max(np.median(s["r"]), 0.1)
        print(f"    {RANGE_LABEL[i]:<9} {msk.sum():>7} {f_:>7.1%} {p_:>7.1%} {n_:>7.1%} "
              f"{sb:>10.1%} {rs:>8.1%} {np.median(s['band']):>8.3f} "
              f"{np.median(s['sil']):>7.3f} {px:>8.1f}")

    face = cause.sum() - cause[_CAUSE_IX["self"]]
    print(f"\n  fate of every BUMPER-BAND sample that FACES a camera (n={face}); "
          f"{cause[_CAUSE_IX['self']] / cause.sum():.1%} of all samples were on the "
          f"target's own far faces and are excluded:")
    for k, v in sorted(zip(CAUSES, cause, strict=True), key=lambda kv: -kv[1]):
        if v and k != "self":
            print(f"    {k:<10} {v:>12}  {v / face:7.2%}")

    print("\n  by scenario context (where the TARGET is):")
    print(f"    {'context':<11} {'n':>7} {'full':>7} {'part':>7} {'blind':>7} "
          f"{'sil-blind':>10} {'rescue':>8}   dominant blind cause")
    for ci, cl in enumerate(CONTEXTS):
        msk = rec["ctx"] == ci
        if not msk.any():
            continue
        sc = rec[msk]
        bl = sc["band"] == 0
        bc = np.bincount(sc["cause"][bl], minlength=len(CAUSES))
        dom = "  ".join(f"{CAUSES[i]} {bc[i] / max(bl.sum(), 1):.0%}"
                        for i in np.argsort(-bc)[:3] if bc[i])
        rs = (bl & (sc["sil"] > 0.10)).sum() / max(bl.sum(), 1)
        print(f"    {cl:<11} {msk.sum():>7} {(sc['band'] >= full_thresh).mean():>7.1%} "
              f"{((sc['band'] > 0) & (sc['band'] < full_thresh)).mean():>7.1%} "
              f"{bl.mean():>7.1%} {(sc['sil'] == 0).mean():>10.1%} {rs:>8.1%}   {dom}")

    print("\n  why a target is NOT fully band-visible, charged once per "
          "(observer, target, frame) over the whole ring:")
    for grp, msk in (("band blind in all cameras", none),
                     ("band partially visible", part)):
        sub = rec[msk]
        if not sub.size:
            continue
        bc = np.bincount(sub["cause"], minlength=len(CAUSES))
        parts = "  ".join(f"{CAUSES[i]} {bc[i] / sub.size:.1%}"
                          for i in np.argsort(-bc) if bc[i])
        print(f"    {grp:<26} (n={sub.size:>7}): {parts}")

    print()
    out = {"n": int(n), "full": float(full.mean()), "partial": float(part.mean()),
           "blind": float(none.mean()), "sil_blind": float(sil_none.mean()),
           "rescue_of_blind": float(rescue.sum() / max(none.sum(), 1)),
           "cause": {k: int(v) for k, v in zip(CAUSES, cause, strict=True)},
           "blind_cause": {CAUSES[i]: int(v) for i, v in
                           enumerate(np.bincount(rec["cause"][none],
                                                 minlength=len(CAUSES))) if v}}
    out["ep_band_all"] = _ep_line(episodes(rec, dt, stride),
                                  "band-blind episodes, any range", obs_s)
    out["ep_band_6m"] = _ep_line(episodes(rec, dt, stride, max_range=6.0),
                                 "band-blind episodes, target within 6 m", obs_s)
    out["ep_sil_6m"] = _ep_line(episodes(rec, dt, stride, "sil", max_range=6.0),
                                "silhouette-blind episodes, within 6 m", obs_s)
    return out


def _capped(rec, tag, cap):
    s = rec[rec["r"] <= cap]
    bl = s["band"] == 0
    bc = np.bincount(s["cause"][bl], minlength=len(CAUSES))
    dom = "  ".join(f"{CAUSES[i]} {bc[i] / max(bl.sum(), 1):.0%}"
                    for i in np.argsort(-bc)[:4] if bc[i])
    print(f"  {tag:<26} n={s.size:>7}  full {(s['band'] >= 0.95).mean():6.1%}  "
          f"part {((s['band'] > 0) & (s['band'] < 0.95)).mean():6.1%}  blind {bl.mean():6.1%}  "
          f"sil-blind {(s['sil'] == 0).mean():6.1%}  rescue "
          f"{(bl & (s['sil'] > 0.10)).sum() / max(bl.sum(), 1):5.1%}   {dom}")


def extra(poses, statics, stride) -> None:
    """The two cuts the headline table cannot show: what the numbers look like once
    out-of-detection-range pairs are dropped, and what a higher mount buys when the
    camera is RE-AIMED rather than just lifted (lifting alone loses the band off the
    bottom of a fixed frustum)."""
    for label, top in (("solid robots", BODY_TOP), ("open-frame superstructure", BAND_HI)):
        rec, _ = run(proposed_5(), poses, statics, stride, robot_top=top)
        print(f"\n=== range-capped headline, 5x AR0234 98 deg, {label} ===")
        for cap in (3.0, 5.0, 6.0, 8.0, 99.0):
            _capped(rec, f"targets within {cap:g} m", cap)

    print("\n=== mount height WITH re-aim (extra nose-down pitch on every camera) ===")
    for z, ep in ((0.40, 0.0), (0.60, 6.0), (0.75, 10.0), (0.90, 14.0), (1.10, 19.0)):
        rigv = [CamSpec(c.name, c.x, c.y, z, c.yaw, c.pitch + math.radians(ep),
                        c.t_left, c.t_right, c.t_up, c.t_down) for c in proposed_5()]
        r, _ = run(rigv, poses, statics, stride)
        bl = r["band"] == 0
        bc = np.bincount(r["cause"][bl], minlength=len(CAUSES))
        dom = "  ".join(f"{CAUSES[i]} {bc[i] / bl.sum():.0%}" for i in np.argsort(-bc)[:4] if bc[i])
        m6 = r["r"] <= 6.0
        print(f"  z={z:.2f} m +{ep:>4.1f} deg: blind {bl.mean():6.1%}  "
              f"(<=6 m {(r['band'][m6] == 0).mean():6.1%})  sil-blind {(r['sil'] == 0).mean():6.1%}"
              f"  mean band {r['band'].mean():.3f}   {dom}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", type=int, default=24)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sweep", action="store_true", help="also run rig/height variants")
    ap.add_argument("--extra", action="store_true",
                    help="range-capped headline + mount-height sweep WITH re-aim")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    statics = static_occluders()
    ko = keepouts(statics)
    poses = [rollout(rng, args.seconds, args.dt, ko) for _ in range(args.rollouts)]
    print(f"{len(poses)} rollouts x {args.seconds}s @ {1/args.dt:.0f} Hz; "
          f"visibility every {args.stride} steps ({args.dt*args.stride:.2f} s); "
          f"{statics.c.shape[0]} static occluder boxes")

    results = {}
    rec, cause = run(proposed_5(), poses, statics, args.stride)
    results["proposed_5x_AR0234_98deg"] = summarize(
        rec, cause, "5x AR0234 @ 98x70 deg, PROPOSED_MOUNTS heights 0.25-0.49 m",
        args.dt, args.stride)

    rec2, cause2 = run(proposed_5(), poses, statics, args.stride, robot_top=BAND_HI)
    results["proposed_5_open_superstructure"] = summarize(
        rec2, cause2,
        "SAME rig, but other robots occlude ONLY up to 0.146 m (open-frame "
        "superstructure, see-through above the bumper) -- the optimistic bracket",
        args.dt, args.stride)

    if args.sweep:
        st = args.stride * 3
        variants = [
            ("as-built 4x OV2311 (82.9x66.8 deg, z 0.25-0.49 m)", as_built_4()),
            ("5x AR0234 narrower 70x50 deg lens, same mounts", proposed_5(70.0, 50.0)),
            ("5x AR0234 98 deg, ALL cameras at z=0.60 m", proposed_5(z_override=0.60)),
            ("5x AR0234 98 deg, ALL cameras at z=0.75 m", proposed_5(z_override=0.75)),
            ("5x AR0234 98 deg, ALL cameras at z=0.90 m", proposed_5(z_override=0.90)),
            ("5x AR0234 98 deg, ALL cameras at z=1.10 m", proposed_5(z_override=1.10)),
        ]
        for lab, rigv in variants:
            r2, c2 = run(rigv, poses, statics, st)
            results[lab] = summarize(r2, c2, lab, args.dt, st)

    if args.extra:
        extra(poses, statics, args.stride * 3)

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
