"""Occlusion-stratified evaluation of the bumper-band robot detector + tracker.

    uv run python scripts/perception/robot_detect_eval.py --rollouts 8 --seconds 20

Six robots run the same kinematic scenario model the occlusion census uses
(``occlusion_census.rollout`` — cycling, defending, pinning, corridor traffic), robot0
is the observer, and every frame is RENDERED through the real intrinsics and fed to
``detect_robots``. Nothing here reads a detection's own estimate to decide which bucket
it belongs in: **every stratum is cut on GROUND TRUTH**, both the range and the visible
fraction. ``measure_detectors.py:95`` bucketed the fuel detector by its own reported
range, which hides exactly the errors that matter (a detection that ranges 4 m long is
scored in the far bucket where the tolerance is loose).

Ground-truth visibility is ray-cast with ``mujoco.mj_ray`` against the geometry the
renderer actually draws (geom groups 0-2 — the meshes, not the hidden collision boxes),
from the true camera position to samples around the target's bumper perimeter, with
back-facing samples culled and the frustum applied. So "visible fraction" here means
what this camera can see of the face this target is showing it.

Reported, all stratified: position error p50/p90, velocity error p50/p90, recall,
false-positive rate, alliance-ID accuracy, per-frame compute.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# THE HEADLINE IS UNCONDITIONAL. ``Rec.near_err`` is the distance from a target to the
# NEAREST detection in the frame, with no gate at all: if the closest thing the detector
# produced is 2 m away, that is a 2 m error, not a missed detection. The earlier version
# of this script only recorded an error when a detection fell within MATCH_M, which made
# every reported accuracy P(err < 0.5 | err <= 0.75) — a truncated distribution quoted
# next to the unconditional 17-placement bar. MATCH_M survives only to DECOMPOSE that
# number into recall and conditional accuracy, and every table prints both.
MATCH_M = 0.75  # a detection within this of a true robot centre is that robot
# Between MATCH_M and this a detection is a badly centred view of a REAL robot (a
# half-visible band centres on its visible half); beyond it there is no robot at all.
# Collapsing the two into one "false positive" number hides which problem you have.
PHANTOM_M = 1.5
VIS_BUCKETS = ((0.95, 1.01, "full  >=0.95"), (0.60, 0.95, "partial 0.60-0.95"),
               (0.30, 0.60, "partial 0.30-0.60"), (0.05, 0.30, "partial 0.05-0.30"),
               (-0.01, 0.05, "occluded <0.05"))
RANGE_BUCKETS = ((0.0, 1.5), (1.5, 3.0), (3.0, 5.0), (5.0, 8.0), (8.0, 99.0))
N_PERIM = 32


@dataclass
class Rec:
    """One (frame, target) observation, stratified on ground truth only."""

    t: float
    rollout: int
    target: int
    gt_range: float
    gt_bearing: float  # true bearing in the EGO body frame, deg, 0 = dead ahead
    gt_frac: float  # best camera's visible fraction of the front-facing band
    in_fov: bool
    occluded_recently: bool
    near_err: float  # UNGATED distance to the nearest detection anywhere in the frame
    pos_err: float  # nan when no detection matched
    trk_pos_err: float  # nan when no track matched; this is what the policy consumes
    alliance_ok: bool
    vel_err: float  # nan when no track matched
    trk_sigma_pos: float
    trk_sigma_vel: float
    trk_age: float
    n_det: int
    trk_outside_3sig: bool  # is the track's error past 3x its own declared 1-sigma
    n_near_3m: int  # opponents within 3 m of the ego: the scene-density stratum


def _sim(n_robots: int, seed: int, res: tuple[int, int]):
    from pwrdrive.assets.scene import build_visual_assets
    from pwrdrive.config.models import Alliance, Config, RenderConfig, RobotEntry
    from pwrdrive.core.sim import Sim

    robots = tuple(
        RobotEntry(
            name=f"r{i}",
            alliance=Alliance.BLUE if i < n_robots // 2 else Alliance.RED,
            start_pose=(1.2 + 0.9 * i, 1.0 + 0.9 * i, 0.0),
            cameras=(i == 0),
        )
        for i in range(n_robots)
    )
    cfg = Config(
        seed=seed,
        render=RenderConfig(meshes=True, width=res[0], height=res[1]),
        robots=robots,
    )
    sim = Sim(cfg, visual=build_visual_assets())
    sim.reset(seed)
    return sim


def _perimeter(footprint: float) -> np.ndarray:
    """Points around a square bumper perimeter, body frame, plus outward normals."""
    a = 0.5 * footprint
    per = N_PERIM // 4
    pts, nrm = [], []
    for sx, sy, nx, ny in ((1, 0, 1, 0), (0, 1, 0, 1), (-1, 0, -1, 0), (0, -1, 0, -1)):
        for k in range(per):
            u = -a + (k + 0.5) * (2 * a / per)
            pts.append([a * sx + u * sy, a * sy + u * sx])
            nrm.append([nx, ny])
    return np.concatenate([np.array(pts), np.array(nrm)], axis=1)


class Visibility:
    """Ground-truth band visibility by ray casting the rendered geometry."""

    def __init__(self, model, data, footprint: float, band_mid: float):
        import mujoco

        self._mj = mujoco
        self.m, self.d = model, data
        self.perim = _perimeter(footprint)
        self.z = band_mid
        self.groups = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        self.body_root = np.zeros(model.nbody, dtype=np.int32)
        self.geom_root = np.zeros(model.ngeom, dtype=np.int32)
        for b in range(model.nbody):
            root, r = b, b
            while r > 0:
                root = r
                r = int(model.body_parentid[r])
            self.body_root[b] = root
        for g in range(model.ngeom):
            self.geom_root[g] = self.body_root[int(model.geom_bodyid[g])]
        self.robot_root = {}
        for i in range(64):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"robot{i}")
            if bid < 0:
                break
            self.robot_root[i] = int(bid)
        self._hidden: np.ndarray | None = None
        self._saved: np.ndarray | None = None

    def hide(self, robot_i: int) -> None:
        """Take one robot out of the ray cast. ``mj_ray``'s ``bodyexclude`` is a single
        body and a robot is a whole subtree (mesh root, turret, cam root), so the
        observer has to be removed by geom group instead — otherwise every ray dies in
        the ego's own chassis, which the camera sits inside."""
        gs = np.flatnonzero(self.geom_root == self.robot_root[robot_i])
        self._hidden = gs
        self._saved = self.m.geom_group[gs].copy()
        self.m.geom_group[gs] = 5

    def restore(self) -> None:
        if self._hidden is not None:
            self.m.geom_group[self._hidden] = self._saved
            self._hidden = None

    def fraction(self, cam_xyz, cam_yaw, cam_pitch, calib, ego_i, tgt_i, tgt_pose):
        """(visible_fraction, in_fov) for one (camera, target) pair."""
        c, s = math.cos(tgt_pose[2]), math.sin(tgt_pose[2])
        p = self.perim
        w = np.empty((p.shape[0], 3))
        w[:, 0] = tgt_pose[0] + c * p[:, 0] - s * p[:, 1]
        w[:, 1] = tgt_pose[1] + s * p[:, 0] + c * p[:, 1]
        w[:, 2] = self.z
        nx = c * p[:, 2] - s * p[:, 3]
        ny = s * p[:, 2] + c * p[:, 3]
        to_cam = np.stack([cam_xyz[0] - w[:, 0], cam_xyz[1] - w[:, 1]], axis=1)
        front = (nx * to_cam[:, 0] + ny * to_cam[:, 1]) > 0
        if not front.any():
            return 0.0, False
        gid = np.zeros(1, dtype=np.int32)
        n_fov, n_vis = 0, 0
        cyaw, syaw = math.cos(cam_yaw), math.sin(cam_yaw)
        cp_, sp_ = math.cos(cam_pitch), math.sin(cam_pitch)
        fx, fy = float(calib.K[0, 0]), float(calib.K[1, 1])
        cx0, cy0 = float(calib.K[0, 2]), float(calib.K[1, 2])
        org = np.asarray(cam_xyz, dtype=float)
        for j in np.flatnonzero(front):
            dv = w[j] - org
            fh = cyaw * dv[0] + syaw * dv[1]  # forward, camera-yaw frame
            lh = -syaw * dv[0] + cyaw * dv[1]  # left
            if fh <= 0.05:
                continue
            drop = -dv[2]
            yn = (drop * cp_ - fh * sp_) / (fh * cp_ + drop * sp_)
            fwd = -yn * sp_ + cp_
            xn = fwd * (-lh) / fh
            u, v = cx0 + fx * xn, cy0 + fy * yn
            if not (0 <= u < calib.width and 0 <= v < calib.height):
                continue
            n_fov += 1
            dist = float(np.linalg.norm(dv))
            hit = self._mj.mj_ray(
                self.m, self.d, org, dv / dist, self.groups, 1, -1, gid,
            )
            if hit < 0 or hit >= dist - 0.03 or (
                gid[0] >= 0 and int(self.geom_root[gid[0]]) == self.robot_root[tgt_i]
            ):
                n_vis += 1
        if n_fov == 0:
            return 0.0, False
        return n_vis / float(front.sum()), True


def _cam_world(pose, m):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.array([pose[0] + c * m.x - s * m.y, pose[1] + s * m.x + c * m.y, m.z])


def _pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def _table(recs: list[Rec], key, buckets, title: str) -> None:
    """One row per stratum. The first three columns are UNCONDITIONAL — every target in
    the stratum that is inside some frustum counts, and a target with no detection
    anywhere counts as an error of infinity, not as an absent sample."""
    print(f"\n{title}")
    print(f"  {'stratum':<20}{'n':>7}{'P(<0.5m)':>10}{'p50 near':>10}{'p90 near':>10}"
          f"{'recall':>8}{'p50|det':>9}{'<0.5|det':>9}{'ally':>7}{'p50 trk':>9}"
          f"{'P(>3sig)':>10}")
    for lo, hi, name in buckets:
        sel = [r for r in recs if lo <= key(r) < hi and r.in_fov]
        if not sel:
            continue
        near = np.array([r.near_err for r in sel])
        det = [r for r in sel if np.isfinite(r.pos_err)]
        pe = np.array([r.pos_err for r in det])
        ally = [r.alliance_ok for r in det]
        tk = np.array([r.trk_pos_err for r in sel if np.isfinite(r.trk_pos_err)])
        out = np.array([r.trk_outside_3sig for r in sel if np.isfinite(r.trk_pos_err)])
        print(f"  {name:<20}{len(sel):7d}{(near < 0.5).mean():10.1%}"
              f"{_pct(np.minimum(near, 99), 50):10.3f}{_pct(np.minimum(near, 99), 90):10.3f}"
              f"{len(det) / len(sel):8.1%}"
              f"{_pct(pe, 50):9.3f}"
              f"{(pe < 0.5).mean() if len(pe) else float('nan'):9.1%}"
              f"{np.mean(ally) if ally else float('nan'):7.1%}"
              f"{_pct(tk, 50):9.3f}{out.mean() if out.size else float('nan'):10.1%}")


def _tracker_sweep(replay, dt, alliances, RobotTracker, TrackerConfig) -> None:
    """Re-run the recorded detection stream through alternative filter settings.

    The detections are fixed, so this isolates the filter from the detector: whatever
    velocity error survives every setting is the detector's sigma_p and the revisit
    pattern, not a tuning failure. docs/robot_detection.md §8 predicts exactly that —
    rate is not the lever and neither is the motion model.
    """
    print("\nTRACKER SWEEP on the recorded detection stream (detector held fixed)")
    print(f"  {'accel_sigma':>12}{'gate':>7}{'n':>7}{'p50 vel':>9}{'p90 vel':>9}"
          f"{'p50 v smth':>11}{'p50 trk pos':>13}{'p90 trk pos':>13}")
    # The scenario generator's separation solver produces p99 accelerations of 40 m/s^2
    # against a robot's real 6.2, so the frame-to-frame truth velocity carries jitter no
    # filter should follow. The smoothed column is the same error against a 5-tap truth.
    smooth: dict[tuple[int, int], np.ndarray] = {}
    by_ro: dict[int, list[int]] = {}
    for idx, (ro, _t, _d, _tr) in enumerate(replay):
        by_ro.setdefault(ro, []).append(idx)
    for ro, idxs in by_ro.items():
        arr = np.stack([replay[i][3] for i in idxs])
        v = np.gradient(arr, dt, axis=0)
        k = np.ones(5) / 5.0
        vsm = np.stack([
            np.stack([np.convolve(v[:, i, j], k, "same") for j in range(2)], axis=1)
            for i in range(arr.shape[1])
        ], axis=1)
        for n, i in enumerate(idxs):
            smooth[(ro, i)] = vsm[n]
    for accel in (1.5, 2.5, 4.0, 6.0):
        for gate in (9.21, 5.99):
            trk = None
            last_ro = None
            ve, vs, pe = [], [], []
            for idx, (ro, t, dets, truth) in enumerate(replay):
                if ro != last_ro:
                    trk = RobotTracker(TrackerConfig(accel_sigma=accel, gate_chi2=gate))
                    last_ro, prev = ro, None
                tracks = trk.update(dets, t)
                for i in range(truth.shape[0]):
                    cand = [
                        tr for tr in tracks
                        if tr.alliance == alliances[i + 1]
                        and float(np.linalg.norm(tr.pos - truth[i])) <= 1.5
                    ]
                    if not cand:
                        continue
                    tr = min(cand, key=lambda z: float(np.linalg.norm(z.pos - truth[i])))
                    pe.append(float(np.linalg.norm(tr.pos - truth[i])))
                    if prev is not None and tr.n_updates >= 3:
                        ve.append(float(np.linalg.norm(
                            tr.vel - (truth[i] - prev[i]) / dt)))
                        vsm = smooth.get((ro, idx))
                        if vsm is not None:
                            vs.append(float(np.linalg.norm(tr.vel - vsm[i])))
                prev = truth
            print(f"  {accel:12.1f}{gate:7.2f}{len(ve):7d}{_pct(np.array(ve), 50):9.3f}"
                  f"{_pct(np.array(ve), 90):9.3f}{_pct(np.array(vs), 50):11.3f}"
                  f"{_pct(np.array(pe), 50):13.3f}{_pct(np.array(pe), 90):13.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", type=int, default=6)
    ap.add_argument("--seconds", type=float, default=16.0)
    ap.add_argument("--rate", type=float, default=15.0)
    ap.add_argument("--band", choices=("sim", "rule"), default="sim")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--robots", type=int, default=6)
    args = ap.parse_args()

    os.environ.setdefault("PWRDRIVE_CAMERA_RIG", "ar0234_5cam")
    import mujoco
    from occlusion_census import keepouts, rollout, static_occluders  # noqa: E402

    from pwrdrive.perception.calibration import CALIB_RES, CAMERA_CALIB
    from pwrdrive.perception.robot_detect import (
        RULE_BAND,
        SIM_BAND,
        RobotDetectorConfig,
        RobotTracker,
        TrackerConfig,
        detect_robots,
        field_static_boxes,
    )
    from pwrdrive.render.cameras import CAMERA_ORDER, FeedRenderer, reconciled_mounts

    band = SIM_BAND if args.band == "sim" else RULE_BAND
    cfg = RobotDetectorConfig(band=band)
    bumps = field_static_boxes()
    mounts = reconciled_mounts()
    sim = _sim(args.robots, args.seed, CALIB_RES)
    model, data = sim.model, sim._data  # noqa: SLF001 (read-only kinematics)
    adr = sim._qpos_adr  # noqa: SLF001
    vis = Visibility(model, data, band.footprint, 0.5 * (band.z_lo + band.z_hi))
    fr = FeedRenderer(sim, 0)
    alliances = ["blue"] * (args.robots // 2) + ["red"] * (args.robots - args.robots // 2)

    ko = keepouts(static_occluders())
    dt = 1.0 / args.rate
    recs: list[Rec] = []
    replay: list[tuple] = []
    det_ms: list[float] = []
    frame_ms: list[tuple[int, float]] = []
    maha: list[float] = []
    resid: list[tuple] = []
    matched: list[bool] = []
    n_det_total = n_near = n_phantom = n_frames = 0
    blind_hist: dict[int, list[tuple[float, bool]]] = {i: [] for i in range(args.robots)}

    print(f"rig {os.environ['PWRDRIVE_CAMERA_RIG']} {CALIB_RES}  cameras {len(CAMERA_ORDER)}"
          f"  band {args.band} [{band.z_lo:.4f}, {band.z_hi:.4f}] footprint {band.footprint}")
    t_wall = time.perf_counter()
    for ro in range(args.rollouts):
        rng = np.random.default_rng(args.seed * 1000 + ro)
        poses = rollout(rng, args.seconds, dt, ko)
        tracker = RobotTracker()
        for i in blind_hist:
            blind_hist[i] = []
        for step in range(poses.shape[0]):
            t = step * dt
            for i in range(args.robots):
                x, y, yaw = poses[step, i]
                q = adr[i]
                data.qpos[q : q + 3] = (x, y, data.qpos[q + 2])
                data.qpos[q + 3 : q + 7] = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
            mujoco.mj_forward(model, data)
            ego = poses[step, 0]
            dets = []
            for cam in CAMERA_ORDER:
                img = fr.render(cam)
                m = mounts[cam]
                cxyz = _cam_world(ego, m)
                t0 = time.perf_counter()
                d = detect_robots(
                    img, CAMERA_CALIB[cam], cxyz, ego[2] + m.yaw, m.pitch, cfg,
                    ego_pose=tuple(ego), camera=cam, bumps=bumps,
                )
                det_ms.append((time.perf_counter() - t0) * 1e3)
                dets.extend(d)
            n_frames += 1
            n_det_total += len(dets)

            truth = poses[step, 1:, :2]
            n_near_3m = int((np.linalg.norm(truth - ego[:2], axis=1) < 3.0).sum())
            frame_ms.append((n_near_3m, sum(det_ms[-len(CAMERA_ORDER):])))
            det_pts = (
                np.stack([d.field_xy for d in dets]) if dets else np.zeros((0, 2))
            )
            for d in dets:
                dd = np.linalg.norm(truth - d.field_xy, axis=1)
                k = int(dd.argmin())
                e = float(dd[k])
                if e > PHANTOM_M:
                    n_phantom += 1
                elif e > MATCH_M:
                    n_near += 1
                # Every detection enters the covariance calibration, including the ones
                # far from any robot. Conditioning on "within 1.5 m of a robot" discards
                # exactly the detections that are by construction outside any ellipse
                # and reports a calibration for a sample the tracker never sees.
                y = d.field_xy - truth[k]
                matched.append(e <= MATCH_M)
                maha.append(float(y @ np.linalg.solve(d.cov, y)))
                los = d.field_xy - np.array(_cam_world(ego, mounts[d.camera])[:2])
                los /= max(float(np.linalg.norm(los)), 1e-9)
                resid.append((float(y @ los),
                              float(y @ np.array([-los[1], los[0]])),
                              d.sigma_along, d.sigma_cross, e))

            replay.append((ro, t, list(dets), poses[step, 1:, :2].copy()))
            tracks = tracker.update(dets, t)
            vis.hide(0)
            for i in range(1, args.robots):
                tp = poses[step, i]
                frac, in_fov = 0.0, False
                for cam in CAMERA_ORDER:
                    m = mounts[cam]
                    f, fov = vis.fraction(
                        _cam_world(ego, m), ego[2] + m.yaw, m.pitch,
                        CAMERA_CALIB[cam], 0, i, tp,
                    )
                    frac = max(frac, f)
                    in_fov = in_fov or fov
                hist = blind_hist[i]
                recent = any(b for (tt, b) in hist if tt >= t - 1.0)
                hist.append((t, frac < 0.05))
                del hist[: max(0, len(hist) - int(1.0 / dt) - 2)]
                near_err = (
                    float(np.min(np.linalg.norm(det_pts - tp[:2], axis=1)))
                    if det_pts.shape[0]
                    else float("inf")
                )
                cand = [
                    (float(np.linalg.norm(d.field_xy - tp[:2])), d)
                    for d in dets
                    if np.linalg.norm(d.field_xy - tp[:2]) <= MATCH_M
                ]
                pos_err, ally_ok = float("nan"), False
                if cand:
                    err, best = min(cand, key=lambda z: z[0])
                    pos_err, ally_ok = err, best.alliance == alliances[i]
                dxy = tp[:2] - ego[:2]
                bearing_deg = math.degrees(
                    math.atan2(
                        -math.sin(ego[2]) * dxy[0] + math.cos(ego[2]) * dxy[1],
                        math.cos(ego[2]) * dxy[0] + math.sin(ego[2]) * dxy[1],
                    )
                )
                v_true = (
                    (poses[step, i, :2] - poses[step - 1, i, :2]) / dt
                    if step > 0
                    else np.zeros(2)
                )
                tk = [
                    tr for tr in tracks
                    if tr.alliance == alliances[i]
                    and np.linalg.norm(tr.pos - tp[:2]) <= 1.5
                ]
                nan = float("nan")
                vel_err, trk_err, s_p, s_v, age = nan, nan, nan, nan, nan
                out3 = False
                if tk:
                    tr = min(tk, key=lambda z: float(np.linalg.norm(z.pos - tp[:2])))
                    trk_err = float(np.linalg.norm(tr.pos - tp[:2]))
                    if tr.n_updates >= 3:
                        vel_err = float(np.linalg.norm(tr.vel - v_true))
                    s_p, s_v, age = tr.sigma_pos, tr.sigma_vel, tr.age
                    out3 = trk_err > 3.0 * s_p
                recs.append(
                    Rec(t, ro, i, float(np.linalg.norm(tp[:2] - ego[:2])), bearing_deg,
                        frac, in_fov, recent, near_err, pos_err, trk_err, ally_ok,
                        vel_err, s_p, s_v, age, len(cand), out3, n_near_3m)
                )
            vis.restore()
        print(f"  rollout {ro}: {poses.shape[0]} frames, "
              f"{time.perf_counter() - t_wall:.0f}s elapsed", flush=True)
    fr.close()

    print(f"\n{'=' * 92}\nn = {len(recs)} (frame, target) observations over {n_frames} frames "
          f"x {len(CAMERA_ORDER)} cameras\n{'=' * 92}")
    inf = [r for r in recs if r.in_fov]
    det = [r for r in inf if np.isfinite(r.pos_err)]
    pe = np.array([r.pos_err for r in det])
    near = np.array([r.near_err for r in inf])
    print(f"OVERALL (targets with any band sample in any frustum): n={len(inf)}")
    print("  --- UNCONDITIONAL: distance from the target to the NEAREST detection ---")
    print(f"  P(nearest detection < 0.5 m) {(near < 0.5).mean():.1%}")
    print(f"  nearest-detection distance   p50 {_pct(np.minimum(near, 99), 50):.3f} m"
          f"   p90 {_pct(np.minimum(near, 99), 90):.3f} m")
    print(f"  P(nothing within 1.5 m)      {(near >= 1.5).mean():.1%}")
    print("  --- decomposition (the gate is 0.75 m; these are conditional) ---")
    print(f"  recall                       {len(det) / max(len(inf), 1):.1%}")
    print(f"  position error   p50 {_pct(pe, 50):.3f} m   p90 {_pct(pe, 90):.3f} m")
    print(f"  within 0.5 m | matched       {(pe < 0.5).mean():.1%}")
    ve = np.array([r.vel_err for r in inf if np.isfinite(r.vel_err)])
    print(f"  velocity error   p50 {_pct(ve, 50):.3f} m/s p90 {_pct(ve, 90):.3f} m/s "
          f"(n={len(ve)})")
    print(f"  alliance ID correct          "
          f"{np.mean([r.alliance_ok for r in det]) if det else float('nan'):.1%}")
    te = np.array([r.trk_pos_err for r in inf if np.isfinite(r.trk_pos_err)])
    print("  TRACK position error (what the policy reads, all live tracks incl. coasting)")
    print(f"                   p50 {_pct(te, 50):.3f} m   p90 {_pct(te, 90):.3f} m  "
          f"n={len(te)}  within 0.5 m {(te < 0.5).mean():.1%}")
    print(f"  detections {n_det_total}; near-miss (>{MATCH_M} m, <={PHANTOM_M} m of a real "
          f"robot) {n_near} ({n_near / max(n_det_total, 1):.1%}); "
          f"PHANTOM (>{PHANTOM_M} m from every robot) {n_phantom} "
          f"({n_phantom / max(n_det_total, 1):.1%}, "
          f"{n_phantom / max(n_frames, 1):.2f} per frame over {len(CAMERA_ORDER)} cameras)")
    print(f"  detect cost per camera-frame p50 {_pct(np.array(det_ms), 50):.1f} ms  "
          f"p90 {_pct(np.array(det_ms), 90):.1f} ms  "
          f"x{len(CAMERA_ORDER)} = {len(CAMERA_ORDER) * _pct(np.array(det_ms), 50):.1f} ms/frame")

    # Compute conditioned on SCENE DENSITY. A median over all frames is a median over
    # frames in which nothing is visible; the frames the policy needs are the crowded
    # ones, and they are the expensive ones.
    fm = np.array(frame_ms)
    print("\nCOMPUTE BY SCENE DENSITY (whole 5-camera frame, ms)")
    print(f"  {'opponents within 3 m':<24}{'frames':>8}{'p50':>8}{'p90':>8}{'p99':>8}{'max':>8}")
    for lo, hi, name in ((0, 1, "0"), (1, 2, "1"), (2, 3, "2"), (3, 99, "3 or more")):
        s = (fm[:, 0] >= lo) & (fm[:, 0] < hi)
        if not s.any():
            continue
        q = fm[s, 1]
        print(f"  {name:<24}{int(s.sum()):8d}{_pct(q, 50):8.1f}{_pct(q, 90):8.1f}"
              f"{_pct(q, 99):8.1f}{q.max():8.1f}")

    _table(recs, lambda r: r.gt_frac, VIS_BUCKETS,
           "BY GROUND-TRUTH VISIBLE FRACTION (best camera)")
    _table(recs, lambda r: r.gt_bearing,
           [(a, b, f"{a:+.0f} to {b:+.0f} deg") for a, b in
            ((-180, -140), (-140, -100), (-100, -60), (-60, -20), (-20, -5),
             (-5, 5), (5, 20), (20, 60), (60, 100), (100, 140), (140, 180))],
           "BY TRUE BEARING IN THE EGO BODY FRAME (0 = dead ahead)")
    _table(recs, lambda r: r.gt_range,
           [(a, b, f"{a:.1f}-{b:.1f} m") for a, b in RANGE_BUCKETS],
           "BY GROUND-TRUTH RANGE")
    part = [r for r in recs if 0.05 <= r.gt_frac < 0.95]
    _table(part, lambda r: r.gt_range,
           [(a, b, f"{a:.1f}-{b:.1f} m") for a, b in RANGE_BUCKETS],
           "PARTIALLY OCCLUDED ONLY (0.05 <= visible fraction < 0.95), by GT range")
    _table(recs, lambda r: 1.0 if r.occluded_recently else 0.0,
           ((0.5, 1.5, "recently occluded"), (-0.5, 0.5, "continuously seen")),
           "RECENTLY OCCLUDED (fully hidden at some point in the last 1.0 s)")

    rs = np.array(resid)
    mm = np.array(matched)
    print("\n  RESIDUAL DECOMPOSITION (detections MATCHED to a real robot, <=0.75 m)")
    q = rs[mm]  # noqa: F841 -- read below
    print(f"    along-range  bias {np.median(q[:, 0]):+.3f} m  |err| p50 "
          f"{np.median(abs(q[:, 0])):.3f}  p90 {np.percentile(abs(q[:, 0]), 90):.3f}"
          f"   declared sigma p50 {np.median(q[:, 2]):.3f}")
    print(f"    cross-range  bias {np.median(q[:, 1]):+.3f} m  |err| p50 "
          f"{np.median(abs(q[:, 1])):.3f}  p90 {np.percentile(abs(q[:, 1]), 90):.3f}"
          f"   declared sigma p50 {np.median(q[:, 3]):.3f}")
    print("  RESIDUAL DECOMPOSITION (ALL detections, no distance censoring)")
    print(f"    along-range  bias {np.median(rs[:, 0]):+.3f} m  |err| p50 "
          f"{np.median(abs(rs[:, 0])):.3f}  p90 {np.percentile(abs(rs[:, 0]), 90):.3f}"
          f"   declared sigma p50 {np.median(rs[:, 2]):.3f}")
    print(f"    cross-range  bias {np.median(rs[:, 1]):+.3f} m  |err| p50 "
          f"{np.median(abs(rs[:, 1])):.3f}  p90 {np.percentile(abs(rs[:, 1]), 90):.3f}"
          f"   declared sigma p50 {np.median(rs[:, 3]):.3f}")
    mh = np.array(maha)
    print("\n  COVARIANCE CALIBRATION (Mahalanobis to the nearest real robot, 2 dof)")
    for lo, hi, nm in ((0.0, 99.0, "ALL detections"), (0.0, 1.5, "within 1.5 m only")):
        s = (rs[:, 4] >= lo) & (rs[:, 4] < hi)
        print(f"    {nm:<20} n={int(s.sum()):6d}  p50 {np.median(mh[s]):6.2f} "
              f"(chi2_2 median 1.39)  inside 68% {(mh[s] <= 2.28).mean():6.1%}  "
              f"95% {(mh[s] <= 5.99).mean():6.1%}  99% {(mh[s] <= 9.21).mean():6.1%}")
    print(f"    P(error > 3x declared 1-sigma major axis) over ALL detections "
          f"{(mh > 9.0).mean():.1%}")

    _tracker_sweep(replay, dt, alliances, RobotTracker, TrackerConfig)

    print("\nTRACKER HONESTY (is the reported sigma bigger than the actual error?)")
    print(f"  {'coast age':<18}{'n':>7}{'p50 |err|':>11}{'p50 sigma_p':>13}"
          f"{'P(|e|>sig_p)':>14}{'p50 sigma_v':>13}{'P(|e|>sig_v)':>14}{'p90 |v err|':>13}")
    for lo, hi, name in ((-0.01, 0.15, "fresh <0.15 s"), (0.15, 0.5, "0.15-0.5 s"),
                         (0.5, 1.5, "0.5-1.5 s"), (1.5, 99.0, ">1.5 s")):
        sel = [r for r in recs if np.isfinite(r.trk_age) and lo <= r.trk_age < hi]
        if not sel:
            continue
        sp = np.array([r.trk_sigma_pos for r in sel])
        sv = np.array([r.trk_sigma_vel for r in sel])
        pv = np.array([r.vel_err for r in sel if np.isfinite(r.vel_err)])
        pp = np.array([r.trk_pos_err for r in sel if np.isfinite(r.trk_pos_err)])
        ex_p = np.array([r.trk_pos_err > r.trk_sigma_pos for r in sel
                         if np.isfinite(r.trk_pos_err)])
        ex_v = np.array([r.vel_err > r.trk_sigma_vel for r in sel
                         if np.isfinite(r.vel_err)])
        print(f"  {name:<18}{len(sel):7d}{_pct(pp, 50):11.3f}{_pct(sp, 50):13.3f}"
              f"{ex_p.mean() if ex_p.size else float('nan'):14.1%}{_pct(sv, 50):13.3f}"
              f"{ex_v.mean() if ex_v.size else float('nan'):14.1%}{_pct(pv, 90):13.3f}")


if __name__ == "__main__":
    main()
