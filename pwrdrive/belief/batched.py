"""The belief layer, batched over (worlds x ego robots).

`pipeline.BeliefPipeline` is one agent's perception chain and runs at ~1.3 k robot-steps/s
against `sim2d`'s ~830 k. That gap, not the renderer, is what decides whether a policy can
be trained against a perception-shaped observation at all (docs/perception_readiness.md §2),
and closing it means carrying a leading batch shape through the frustum tests, the
association and the track allocation. This module is that rewrite; the scalar path stays as
the reference implementation and as the thing that runs on the robot.

Everything here is shaped `(W, R, ...)` — W worlds, R ego robots per world — and every
Python loop that remains is over CAMERAS (4), never over agents. Ground truth arrives with
a world axis only, `(W, N, ...)` and `(W, P, ...)`, and the ego index `(W, R)` selects each
agent's own pose out of it, so agents sharing a world share their truth arrays.

Three deliberate departures from the scalar model, each measured in tests/test_belief.py:

* **Detections per frame are capped** at `d_ball` balls (nearest first) plus one slot per
  other robot plus `d_fp` false positives. The scalar model emits every detection; a
  rectangular batch cannot. The cap only binds when a single frame detects more than
  `d_ball` balls at once, and the nearest are the ones the policy acts on.
* **Ball-pile self-occlusion is tested over the `pile_k` nearest in-frustum balls**, not all
  pairs. The exact test is O(P^2) per agent-camera, which batches to a (W, R, P, P) array;
  restricting it to the near set keeps the effect where piles actually are.
* **Association is mutual-best over two rounds**, not a sequential greedy sweep. For
  separated targets the two agree exactly; they differ only where several detections gate to
  one track, which is the case the scalar model already flags as ambiguous.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pwrdrive.belief.config import BeliefConfig, SensorConfig, TrackerConfig
from pwrdrive.belief.sensor import _BALL_RADIUS, _Mount, default_mounts
from pwrdrive.belief.types import TargetKind

_NDIM = 4
# float32 throughout. At W*R in the hundreds this layer is memory-bandwidth bound, not
# flop bound — the same benchmark that gains nothing from a bigger batch in float64 keeps
# scaling in float32 — and the quantities are metres and probabilities, where 7 digits is
# five more than the 0.06*r depth model justifies. The scalar path stays float64: it is the
# reference, and it is what runs on the robot.
FLOAT = np.float32

__all__ = ["BatchedBelief", "BatchedBeliefPipeline", "BatchedSensorModel", "BatchedTracker"]


def _mount_arrays(mounts: list[_Mount]) -> dict[str, np.ndarray]:
    keys = ("x", "y", "z", "yaw", "hfov", "vfov", "pitch")
    return {k: np.array([getattr(m, k) for m in mounts], float) for k in keys}


@dataclass
class Frame:
    """One camera's detections for the whole batch, in a fixed-width buffer.

    `valid` is the only thing that distinguishes a real detection from an empty slot; every
    downstream operation is masked by it rather than compacted, which is what keeps the
    batch rectangular.
    """

    t_capture: np.ndarray  # (W, R)
    pos: np.ndarray  # (W, R, D, 2) field frame
    cov: np.ndarray  # (W, R, D, 2, 2)
    kind: np.ndarray  # (W, R, D) int8
    valid: np.ndarray  # (W, R, D) bool
    frame_valid: np.ndarray  # (W, R) bool — this agent's camera produced a usable frame


class BatchedSensorModel:
    """Synthetic detections for W x R agents at once.

    Config fields are broadcast to `(W, R, 1)`, so a per-episode domain draw can vary
    perception badness per world without leaving the batch. The one exception is
    `latency_s`: it indexes the truth history ring, so a batch whose latencies differ takes
    a gather that a uniform batch does not.
    """

    def __init__(
        self,
        worlds: int,
        robots: int,
        ego: np.ndarray,
        config: SensorConfig | None = None,
        mounts: list[_Mount] | None = None,
        history_ticks: int = 24,
        body_half_height: float = 0.25,
        d_ball: int = 12,
        d_fp: int = 4,
        pile_k: int = 48,
    ) -> None:
        self._c = config or SensorConfig()
        self.w, self.r = int(worlds), int(robots)
        self.ego = np.asarray(ego, np.int64).reshape(self.w, self.r)
        self._mounts = mounts if mounts is not None else default_mounts()
        self._m = _mount_arrays(self._mounts)
        self.n_cams = len(self._mounts)
        self._body_hz = float(body_half_height)
        self.d_ball, self.d_fp, self.pile_k = int(d_ball), int(d_fp), int(pile_k)

        self._per_cam_hz = self._bcast(self._c.per_camera_hz)
        self._latency = self._bcast(self._c.latency_s)
        self._service_dt = 1.0 / np.maximum(1e-6, self._per_cam_hz)
        self._next_service_t = np.zeros((self.w, self.r, self.n_cams))
        self._hist_n = max(2, int(history_ticks))
        self._hist: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self._ego_err = np.zeros((self.w, self.r, 3))

    def _bcast(self, v) -> np.ndarray:
        return np.broadcast_to(np.asarray(v, float), (self.w, self.r)).copy()

    def reset(self, t: float = 0.0) -> None:
        phase = np.arange(self.n_cams) / max(1, self.n_cams)
        self._next_service_t = t + self._service_dt[..., None] * phase
        self._hist.clear()
        self._ego_err[:] = 0.0

    # -- ego pose error ------------------------------------------------------------------

    def _advance_ego_error(self, dt: float, rng: np.random.Generator) -> None:
        c = self._c
        if c.ego_drift_tau <= 0:
            return
        a = math.exp(-dt / c.ego_drift_tau)
        b = math.sqrt(max(0.0, 1.0 - a * a))
        sig = np.array([c.ego_pos_sigma, c.ego_pos_sigma, c.ego_yaw_sigma])
        self._ego_err = a * self._ego_err + b * sig * rng.standard_normal((self.w, self.r, 3))

    # -- truth history -------------------------------------------------------------------

    def _push_history(self, t, robot_pose, robot_z, fuel_pos, fuel_visible) -> None:
        self._hist.append(
            (t, robot_pose.copy(), robot_z.copy(), fuel_pos.copy(), fuel_visible.copy())
        )
        if len(self._hist) > self._hist_n:
            self._hist.pop(0)

    def _history_index(self, t_capture: np.ndarray) -> np.ndarray | None:
        """Per-agent index of the newest history frame at or before its exposure time."""
        if not self._hist:
            return None
        times = np.array([h[0] for h in self._hist])
        idx = np.searchsorted(times, t_capture, side="right") - 1
        if np.any(idx < 0):
            return None
        return idx

    # -- main entry point ----------------------------------------------------------------

    def observe(
        self,
        t: float,
        dt: float,
        robot_pose: np.ndarray,  # (W, N, 3) TRUE
        robot_z: np.ndarray,  # (W, N)
        fuel_pos: np.ndarray,  # (W, P, 3) TRUE
        fuel_visible: np.ndarray,  # (W, P) bool
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, list[Frame]]:
        """(t_capture (W, R), one Frame per camera). A camera nobody is due for still
        produces a Frame, with `frame_valid` false everywhere — the shape is the point."""
        self._advance_ego_error(dt, rng)
        self._push_history(t, robot_pose, robot_z, fuel_pos, fuel_visible)

        due = self._next_service_t <= t
        self._next_service_t = np.where(due, self._next_service_t + self._service_dt[..., None],
                                        self._next_service_t)
        behind = due & (self._next_service_t <= t)
        self._next_service_t = np.where(behind, t + self._service_dt[..., None],
                                        self._next_service_t)

        t_capture = t - self._latency
        hidx = self._history_index(t_capture)
        if hidx is None:
            return t_capture, self._empty_frames(robot_pose.shape[1])
        uniform = int(hidx.max()) == int(hidx.min())
        if uniform:
            _, pose_h, z_h, fuel_h, vis_h = self._hist[int(hidx.flat[0])]
            pose_h, z_h = pose_h[:, None], z_h[:, None]  # (W, 1, N, ...)
            fuel_h, vis_h = fuel_h[:, None], vis_h[:, None]
        else:
            pose_stack = np.stack([h[1] for h in self._hist])  # (H, W, N, 3)
            z_stack = np.stack([h[2] for h in self._hist])
            fuel_stack = np.stack([h[3] for h in self._hist])
            vis_stack = np.stack([h[4] for h in self._hist])
            wi = np.arange(self.w)[:, None]
            pose_h, z_h = pose_stack[hidx, wi], z_stack[hidx, wi]
            fuel_h, vis_h = fuel_stack[hidx, wi], vis_stack[hidx, wi]

        frames = [
            self._render_frame(t_capture, c, due[..., c], pose_h, z_h, fuel_h, vis_h, rng)
            for c in range(self.n_cams)
        ]
        return t_capture, frames

    def _det_width(self, n_robots: int) -> int:
        return self.d_ball + n_robots + self.d_fp

    def _empty_frames(self, n_robots: int = 1) -> list[Frame]:
        d = self._det_width(n_robots)
        z = np.zeros((self.w, self.r, d))
        return [
            Frame(
                t_capture=np.zeros((self.w, self.r)),
                pos=np.zeros((self.w, self.r, d, 2)),
                cov=np.zeros((self.w, self.r, d, 2, 2)),
                kind=np.zeros((self.w, self.r, d), np.int8),
                valid=np.zeros_like(z, bool),
                frame_valid=np.zeros((self.w, self.r), bool),
            )
            for _ in range(self.n_cams)
        ]

    # -- geometry ------------------------------------------------------------------------

    def _camera_pose(self, cam: int, pose_ego: np.ndarray, z_ego: np.ndarray, err):
        """(cam_xyz (W, R, 3), cam_yaw (W, R)). err=0 gives the TRUE pose, which is what
        the camera SEES; the drifted pose is what detections are back-projected through."""
        m = self._m
        x = pose_ego[..., 0] + err[..., 0]
        y = pose_ego[..., 1] + err[..., 1]
        yaw = pose_ego[..., 2] + err[..., 2]
        c, s = np.cos(yaw), np.sin(yaw)
        return (
            np.stack(
                [
                    x + c * m["x"][cam] - s * m["y"][cam],
                    y + s * m["x"][cam] + c * m["y"][cam],
                    (z_ego - self._body_hz) + m["z"][cam],
                ],
                axis=-1,
            ),
            yaw + m["yaw"][cam],
        )

    def _geometry(self, cam, cam_xyz, cam_yaw, xy, z):
        """(in_fov, range), both (W, R, T). Occlusion is the other expensive half and runs
        on a near-field subset; bearing is only needed for what actually gets measured, so
        `_bearing` is a separate call on the selected targets.

        No arctan2 here, on purpose. Both FOV tests are cone memberships, and comparing a
        tangent against a ratio decides them exactly: |bearing| < hfov/2 is |lat| <
        fwd*tan(hfov/2), and |elev + pitch| < vfov/2 is a two-sided bound on dz/range. Over
        a 504-ball pool the two arctan2 calls this replaces were the whole frame's cost —
        the scalar model dodged them by compacting to the ~10% that pass, which a
        rectangular batch cannot do.
        """
        m = self._m
        d = xy - cam_xyz[..., None, :2]
        cy, sy = np.cos(cam_yaw)[..., None], np.sin(cam_yaw)[..., None]
        fwd = d[..., 0] * cy + d[..., 1] * sy
        lat = -d[..., 0] * sy + d[..., 1] * cy
        rng_h = np.sqrt(fwd * fwd + lat * lat)
        t_h = math.tan(m["hfov"][cam] / 2.0)
        lo = math.tan(-m["vfov"][cam] / 2.0 - m["pitch"][cam])
        hi = math.tan(m["vfov"][cam] / 2.0 - m["pitch"][cam])
        dz = z - cam_xyz[..., None, 2]
        r_safe = np.maximum(rng_h, 1e-6)
        in_fov = (
            (fwd > 0.0)
            & (rng_h < self._c.max_range)
            & (np.abs(lat) < fwd * t_h)
            & (dz > r_safe * lo)
            & (dz < r_safe * hi)
        )
        return in_fov, rng_h

    def _bearing(self, cam_xyz, cam_yaw, xy):
        d = xy - cam_xyz[..., None, :2]
        cy, sy = np.cos(cam_yaw)[..., None], np.sin(cam_yaw)[..., None]
        return np.arctan2(-d[..., 0] * sy + d[..., 1] * cy, d[..., 0] * cy + d[..., 1] * sy)

    def _occluded(self, cam_xy, xy, occ_xy, occ_valid, self_radius):
        """Blocked by a nearer bumper disc. (W, R, T, O) throughout; `occ_valid` masks the
        ego out of its own occluder set."""
        rad2 = self._c.robot_occluder_radius**2
        seg = xy - cam_xy[..., None, :]  # (W, R, T, 2)
        seg_len2 = np.maximum((seg * seg).sum(-1), 1e-9)
        rel = occ_xy - cam_xy[..., None, :]  # (W, R, O, 2)
        t = (seg[..., None, :] * rel[..., None, :, :]).sum(-1) / seg_len2[..., None]
        t_cl = np.clip(t, 0.0, 1.0)
        px = rel[..., None, :, 0] - t_cl * seg[..., None, 0]
        py = rel[..., None, :, 1] - t_cl * seg[..., None, 1]
        tx = occ_xy[..., None, :, 0] - xy[..., None, 0]
        ty = occ_xy[..., None, :, 1] - xy[..., None, 1]
        blocking = (
            (px * px + py * py < rad2)
            & (t > 0.02)
            & (t < 0.98)
            & (tx * tx + ty * ty > self_radius**2)
            & occ_valid[..., None, :]
        )
        return blocking.any(-1)

    def _cull_ball_pile(self, vis, rng_h, bearing):
        """Angular-extent cull over the `pile_k` nearest visible balls per agent."""
        k = min(self.pile_k, vis.shape[-1])
        if k < 2:
            return vis
        key = np.where(vis, rng_h, np.inf)
        idx = np.argsort(key, axis=-1)[..., :k]  # (W, R, k), nearest first
        r = np.take_along_axis(key, idx, -1)
        b = np.take_along_axis(bearing, idx, -1)
        live = np.isfinite(r)
        ang = np.arcsin(np.clip(_BALL_RADIUS / np.maximum(r, _BALL_RADIUS), -1.0, 1.0))
        db = np.abs(b[..., None, :] - b[..., :, None])  # [i, j]
        nearer = np.tril(np.ones((k, k), bool), -1).T  # i < j, and r is sorted ascending
        hidden = ((db < ang[..., :, None]) & nearer & live[..., :, None]).any(-2)
        out = vis.copy()
        kept = np.take_along_axis(out, idx, -1) & ~(hidden & live)
        np.put_along_axis(out, idx, kept, -1)
        return out

    def _range_falloff(self, r):
        c = self._c
        span = max(1e-6, c.max_range - c.full_range)
        return np.clip((c.max_range - r) / span, 0.0, 1.0)

    def _measure(self, r_true, bearing_true, cam_est, yaw_est, rng, shape):
        """Polar measurement back-projected through the ESTIMATED pose, with the same
        anisotropic ellipse rotated into the field frame."""
        c = self._c
        sigma_r = c.depth_absrel * r_true
        catastrophic = rng.random(shape) < c.catastrophic_rate
        sigma_r = np.where(catastrophic, sigma_r * c.catastrophic_scale, sigma_r)
        sigma_b = c.pixel_sigma / c.focal_px

        r_meas = np.maximum(r_true + sigma_r * rng.standard_normal(shape), 0.05)
        b_meas = bearing_true + sigma_b * rng.standard_normal(shape)
        theta = yaw_est[..., None] + b_meas
        pos = np.stack(
            [
                cam_est[..., None, 0] + r_meas * np.cos(theta),
                cam_est[..., None, 1] + r_meas * np.sin(theta),
            ],
            axis=-1,
        )
        var_along = sigma_r**2
        var_cross = (r_meas * sigma_b) ** 2
        ct, st = np.cos(theta), np.sin(theta)
        ego_var = c.ego_pos_sigma**2
        cov = np.empty((*shape, 2, 2), FLOAT)
        cov[..., 0, 0] = var_along * ct**2 + var_cross * st**2 + ego_var
        cov[..., 1, 1] = var_along * st**2 + var_cross * ct**2 + ego_var
        cov[..., 0, 1] = cov[..., 1, 0] = (var_along - var_cross) * ct * st
        return pos.astype(FLOAT, copy=False), cov

    def _render_frame(self, t_capture, cam, due, pose_h, z_h, fuel_h, vis_h, rng) -> Frame:
        c = self._c
        n_robots = pose_h.shape[-2]
        ego = self.ego[..., None]
        pose_ego, z_ego = self._ego_truth(pose_h, z_h)
        cam_true, yaw_true = self._camera_pose(cam, pose_ego, z_ego, np.zeros_like(pose_ego))
        cam_est, yaw_est = self._camera_pose(cam, pose_ego, z_ego, self._ego_err)

        rob_xy = np.broadcast_to(pose_h[..., :2], (self.w, self.r, n_robots, 2))
        rob_z = np.broadcast_to(z_h, (self.w, self.r, n_robots))
        not_self = np.arange(n_robots) != ego

        ball_xy = np.broadcast_to(fuel_h[..., :2], (self.w, self.r, fuel_h.shape[-2], 2))
        ball_z = np.broadcast_to(fuel_h[..., 2], (self.w, self.r, fuel_h.shape[-2]))
        ball_live = np.broadcast_to(vis_h, ball_z.shape)

        b_fov_all, b_rng_all = self._geometry(cam, cam_true, yaw_true, ball_xy, ball_z)
        b_fov_all = b_fov_all & ball_live

        # Everything past this point costs O(T x occluders) or O(T^2), so it runs on the
        # `sel_k` NEAREST in-frustum balls rather than the whole 504-ball pool. Only the
        # d_ball nearest ever leave this function, so for the emitted set this is exact as
        # long as sel_k >= d_ball; what it approximates is the global-corruption fraction,
        # which is now over the near set instead of the whole frustum.
        sel_k = min(self.pile_k, b_fov_all.shape[-1])
        key = np.where(b_fov_all, b_rng_all, np.inf)
        part = np.argpartition(key, min(sel_k, key.shape[-1] - 1), axis=-1)[..., :sel_k]
        order = np.argsort(np.take_along_axis(key, part, -1), axis=-1)
        sel = np.take_along_axis(part, order, -1)
        b_rng = np.take_along_axis(b_rng_all, sel, -1)
        b_fov = np.take_along_axis(b_fov_all, sel, -1)
        b_sel_xy = np.take_along_axis(ball_xy, sel[..., None], -2)
        b_bear = self._bearing(cam_true, yaw_true, b_sel_xy)

        b_blocked = self._occluded(
            cam_true[..., :2], b_sel_xy, rob_xy, not_self, _BALL_RADIUS
        ) & b_fov
        r_fov, r_rng = self._geometry(cam, cam_true, yaw_true, rob_xy, rob_z + 0.25)
        r_bear = self._bearing(cam_true, yaw_true, rob_xy)
        r_fov = r_fov & not_self
        r_blocked = self._occluded(cam_true[..., :2], rob_xy, rob_xy, not_self, 0.45) & r_fov

        # A frame more than `global_corruption_occ_frac` blocked is thrown away whole, the
        # way the real detector's residual gate throws it away.
        in_fov_n = b_fov.sum(-1)
        frac = np.where(in_fov_n > 0, b_blocked.sum(-1) / np.maximum(in_fov_n, 1), 0.0)
        corrupt = (in_fov_n > 6) & (frac > c.global_corruption_occ_frac)

        b_vis = self._cull_ball_pile(b_fov & ~b_blocked, b_rng, b_bear)
        r_vis = r_fov & ~r_blocked

        gate_pass = rng.random((self.w, self.r)) < c.frame_gate_pass_rate
        frame_valid = due & gate_pass & ~corrupt

        b_keep = b_vis & (rng.random(b_vis.shape) < c.p_detect_ball * self._range_falloff(b_rng))
        r_keep = r_vis & (rng.random(r_vis.shape) < c.p_detect_robot * self._range_falloff(r_rng))

        # b_rng is already sorted ascending over the selected set, so the first d_ball kept
        # entries ARE the nearest kept ones.
        nb = min(self.d_ball, b_keep.shape[-1])
        take = np.argsort(~b_keep, axis=-1, kind="stable")[..., :nb]
        b_r = np.take_along_axis(b_rng, take, -1)
        b_b = np.take_along_axis(b_bear, take, -1)
        b_ok = np.take_along_axis(b_keep, take, -1)
        b_pos, b_cov = self._measure(b_r, b_b, cam_est, yaw_est, rng, b_r.shape)

        r_pos, r_cov = self._measure(r_rng, r_bear, cam_est, yaw_est, rng, r_rng.shape)

        # A policy that has never seen a false positive will chase them on the field.
        n_fp = rng.poisson(c.false_positive_per_frame, size=(self.w, self.r))
        fp_ok = np.arange(self.d_fp) < n_fp[..., None]
        fp_r = rng.uniform(0.8, c.max_range, size=(self.w, self.r, self.d_fp))
        fp_b = rng.uniform(
            -self._m["hfov"][cam] / 2.0, self._m["hfov"][cam] / 2.0,
            size=(self.w, self.r, self.d_fp),
        )
        fp_pos, fp_cov = self._measure(fp_r, fp_b, cam_est, yaw_est, rng, fp_r.shape)

        pos = np.concatenate([b_pos, r_pos, fp_pos], axis=-2)
        cov = np.concatenate([b_cov, r_cov, fp_cov], axis=-3)
        valid = np.concatenate([b_ok, r_keep, fp_ok], axis=-1) & frame_valid[..., None]
        kind = np.concatenate(
            [
                np.full(b_ok.shape, int(TargetKind.BALL), np.int8),
                np.full(r_keep.shape, int(TargetKind.ROBOT), np.int8),
                np.full(fp_ok.shape, int(TargetKind.BALL), np.int8),
            ],
            axis=-1,
        )
        return Frame(t_capture.astype(FLOAT), pos, cov, kind, valid, frame_valid)

    def camera_xy(self, cam: int, pose_h, z_h) -> np.ndarray:
        """(W, R, 2) TRUE camera position, which is what bounds where a detection can be."""
        pose_ego, z_ego = self._ego_truth(pose_h, z_h)
        cam_xyz, _ = self._camera_pose(cam, pose_ego, z_ego, np.zeros_like(pose_ego))
        return cam_xyz[..., :2]

    def _ego_truth(self, pose_h, z_h):
        n = pose_h.shape[-2]
        ego = self.ego[..., None]
        pose_ego = np.take_along_axis(
            np.broadcast_to(pose_h, (self.w, self.r, n, 3)), ego[..., None], axis=2
        )[:, :, 0, :]
        z_ego = np.take_along_axis(np.broadcast_to(z_h, (self.w, self.r, n)), ego, axis=2)[:, :, 0]
        return pose_ego, z_ego

    def p_detect_at(self, cam: int, xy: np.ndarray, pose_h, z_h) -> np.ndarray:
        """Negative information: P(this camera detects a ball at `xy`) per agent, (W, R, T).

        The scalar model hands the tracker a closure over the frame's geometry; batched,
        the tracker asks for the whole (W, R, K) map at once."""
        n_robots = pose_h.shape[-2]
        ego = self.ego[..., None]
        pose_ego, z_ego = self._ego_truth(pose_h, z_h)
        cam_true, yaw_true = self._camera_pose(cam, pose_ego, z_ego, np.zeros_like(pose_ego))
        rob_xy = np.broadcast_to(pose_h[..., :2], (self.w, self.r, n_robots, 2))
        not_self = np.arange(n_robots) != ego
        z = np.full(xy.shape[:-1], _BALL_RADIUS)
        in_fov, rng_h = self._geometry(cam, cam_true, yaw_true, xy, z)
        blocked = self._occluded(cam_true[..., :2], xy, rob_xy, not_self, _BALL_RADIUS)
        p = self._c.p_detect_ball * self._range_falloff(rng_h)
        return np.where(in_fov & ~blocked, p, 0.0)


@dataclass
class BatchedBelief:
    """The batch's belief at one instant. Slot-major and masked, never compacted: the
    caller reads `alive` (and `kind`) rather than a per-agent variable-length list."""

    t: float
    pos: np.ndarray  # (W, R, K, 2)
    vel: np.ndarray  # (W, R, K, 2)
    conf: np.ndarray  # (W, R, K)
    age: np.ndarray  # (W, R, K)
    kind: np.ndarray  # (W, R, K) int8, -1 dead
    alive: np.ndarray  # (W, R, K) bool
    identity: np.ndarray  # (W, R, K, n_identities)


def _inv2x2(m: np.ndarray) -> np.ndarray:
    a, b, c, d = m[..., 0, 0], m[..., 0, 1], m[..., 1, 0], m[..., 1, 1]
    det = a * d - b * c
    det = np.where(np.abs(det) < 1e-9, 1e-9, det)
    out = np.empty_like(m)
    out[..., 0, 0] = d / det
    out[..., 0, 1] = -b / det
    out[..., 1, 0] = -c / det
    out[..., 1, 1] = a / det
    return out


class BatchedTracker:
    """Multi-target tracker over (W, R) agents with K fixed slots each.

    Slots are partitioned by kind — `[0, max_ball_tracks)` for balls, the rest for robots —
    so allocation never has to search across kinds and a full ball pool cannot starve robot
    tracking. Ball and robot slots are also associated separately, which is what keeps the
    (W, R, D, K) gate matrix from being 220 columns wide for a robot detection.
    """

    def __init__(
        self,
        worlds: int,
        robots: int,
        config: TrackerConfig | None = None,
        n_candidates: int = 48,
    ) -> None:
        self._c = config or TrackerConfig()
        self.n_candidates = int(n_candidates)
        self.w, self.r = int(worlds), int(robots)
        self.n_ball = self._c.max_ball_tracks
        self.cap = self._c.max_ball_tracks + self._c.max_robot_tracks
        s = (self.w, self.r, self.cap)
        self.x = np.zeros((*s, _NDIM), FLOAT)
        self.P = np.zeros((*s, _NDIM, _NDIM), FLOAT)
        self.p_exist = np.zeros(s, FLOAT)
        self.kind = np.full(s, -1, np.int8)
        self.alive = np.zeros(s, bool)
        self.hits = np.zeros(s, np.int32)
        self.last_meas_t = np.zeros(s, FLOAT)
        self.identity = np.full((*s, self._c.n_identities), 1.0 / self._c.n_identities, FLOAT)
        self.t_belief = np.zeros((self.w, self.r), FLOAT)

    def reset(self, t: float = 0.0) -> None:
        self.alive[:] = False
        self.kind[:] = -1
        self.p_exist[:] = 0.0
        self.hits[:] = 0
        self.x[:] = 0.0
        self.P[:] = 0.0
        self.identity[:] = 1.0 / self._c.n_identities
        self.t_belief[:] = t

    # -- motion model --------------------------------------------------------------------

    def _predict(self, x, P, dt, kind, alive):
        """Damped CV. `dt` is (W, R, 1); a zero or negative dt leaves the slot alone."""
        c = self._c
        is_robot = kind == TargetKind.ROBOT
        tau = np.where(is_robot, c.robot_vel_tau, c.ball_vel_tau)
        move = alive & (dt > 0.0)
        d = np.where(move, np.exp(-dt / tau), 1.0)
        g = np.where(tau > 1e5, dt, tau * (1.0 - d))
        g = np.where(move, g, 0.0)

        x_new = x.copy()
        x_new[..., 0] = x[..., 0] + g * x[..., 2]
        x_new[..., 1] = x[..., 1] + g * x[..., 3]
        x_new[..., 2] = d * x[..., 2]
        x_new[..., 3] = d * x[..., 3]

        # F P F^T for F = [[1,0,g,0],[0,1,0,g],[0,0,d,0],[0,0,0,d]], written out: the
        # einsum form is 16x the flops for a matrix that is 3/4 zeros.
        g4 = g[..., None]
        d4 = d[..., None]
        FP = P.copy()
        FP[..., 0, :] = P[..., 0, :] + g4 * P[..., 2, :]
        FP[..., 1, :] = P[..., 1, :] + g4 * P[..., 3, :]
        FP[..., 2, :] = d4 * P[..., 2, :]
        FP[..., 3, :] = d4 * P[..., 3, :]
        gT = g[..., None]
        dT = d[..., None]
        P_new = FP.copy()
        P_new[..., :, 0] = FP[..., :, 0] + gT * FP[..., :, 2]
        P_new[..., :, 1] = FP[..., :, 1] + gT * FP[..., :, 3]
        P_new[..., :, 2] = dT * FP[..., :, 2]
        P_new[..., :, 3] = dT * FP[..., :, 3]

        s2 = c.robot_accel_sigma**2
        q_pp = np.where(is_robot, s2 * dt**4 / 4.0, (c.ball_pos_rw**2) * dt)
        q_pv = np.where(is_robot, s2 * dt**3 / 2.0, 0.0)
        q_vv = np.where(is_robot, s2 * dt**2, (c.ball_vel_rw**2) * dt)
        q_pp, q_pv, q_vv = (np.where(move, q, 0.0) for q in (q_pp, q_pv, q_vv))
        P_new[..., 0, 0] += q_pp
        P_new[..., 1, 1] += q_pp
        P_new[..., 2, 2] += q_vv
        P_new[..., 3, 3] += q_vv
        P_new[..., 0, 2] += q_pv
        P_new[..., 2, 0] += q_pv
        P_new[..., 1, 3] += q_pv
        P_new[..., 3, 1] += q_pv
        return x_new, P_new

    def predict_to(self, t: np.ndarray) -> None:
        t = np.asarray(t, FLOAT)
        dt = (t - self.t_belief)[..., None]
        if not np.any(dt > 0.0):
            self.t_belief = np.maximum(self.t_belief, t)
            return
        self.x, self.P = self._predict(self.x, self.P, dt, self.kind, self.alive)
        self._decay_identity(dt[..., 0])
        self._smear_confusable_identities(dt[..., 0])
        self.t_belief = np.maximum(self.t_belief, t)

    # -- measurement update ---------------------------------------------------------------

    def update(
        self,
        frame: Frame,
        cam_xy: np.ndarray,
        p_detect: np.ndarray | None = None,
        cand: np.ndarray | None = None,
    ) -> None:
        """Fold one camera frame in. Retrodiction has already happened (every camera in a
        tick shares one exposure time), so this is associate -> hit -> spawn -> miss.

        Association runs against the `n_candidates` tracks nearest the CAMERA, not all
        `cap` slots. Every detection in the frame is inside `max_range` of that camera, so
        a track farther than `max_range` plus the gate cannot match one; the subset is a
        cheap exact filter, and it is what stops a 220-slot ball pool from making the gate
        matrix eight times bigger than it needs to be.
        """
        cand = self.candidate_slots(cam_xy) if cand is None else cand
        x_c = self._take(self.x, cand)
        P_c = self._take(self.P, cand)
        kind_c = self._take(self.kind, cand)
        alive_c = self._take(self.alive, cand)
        slot_of_det, det_of_cand, ambiguous = self._associate(frame, x_c, P_c, kind_c, alive_c)
        self._apply_hits(frame, cand, x_c, P_c, det_of_cand, ambiguous)
        self._spawn(frame, slot_of_det)
        if p_detect is not None:
            self._apply_negative_information(p_detect, det_of_cand >= 0, cand)
        self.prune()
        self._resolve_identity_conflicts()

    def candidate_slots(self, cam_xy: np.ndarray) -> np.ndarray:
        """(W, R, n_candidates + max_robot_tracks) slot indices.

        Split by kind on purpose. A single nearest-N over all slots lets a dense ball pile
        crowd the handful of robot slots out of the candidate set, and a robot track that
        is not a candidate cannot be matched — so its detection spawns a duplicate. That
        showed up as +4.4 points of robot ghost rate and 1.74 -> 2.46 robot tracks against
        the scalar reference. Robot slots are few enough to carry whole.
        """
        d = np.linalg.norm(self.x[..., :2, ] - cam_xy[..., None, :], axis=-1)
        key = np.where(self.alive, d, np.inf)[..., : self.n_ball]
        m = min(self.n_candidates, self.n_ball)
        balls = np.argpartition(key, min(m, self.n_ball - 1), axis=-1)[..., :m]
        robots = np.broadcast_to(
            np.arange(self.n_ball, self.cap), (*balls.shape[:-1], self.cap - self.n_ball)
        )
        return np.concatenate([balls, robots], axis=-1)

    def _associate(self, frame: Frame, x_c, P_c, kind_c, alive_c):
        """Mutual-best over two rounds, and it is mutual-best rather than a sequential
        greedy sweep because a sweep is a Python loop over detections.

        Round 1: every free detection proposes to its lowest-Mahalanobis free track; every
        track accepts its lowest-Mahalanobis suitor. Round 2 re-offers the detections whose
        first choice was taken. For separated targets this is exactly what the greedy sweep
        produces; the two differ only where several detections gate to one track, which is
        the case `ambiguous` already flags.

        -> (slot_of_det (W, R, D), det_of_slot (W, R, K), ambiguous (W, R, D)), -1 unmatched.
        """
        c = self._c
        gate = c.gate_mahalanobis**2
        d = frame.pos.shape[-2]
        m = x_c.shape[-2]
        slot_of_det = np.full((self.w, self.r, d), -1, np.int64)
        det_of_slot = np.full((self.w, self.r, m), -1, np.int64)

        # Closed form rather than assembling (W, R, D, K, 2, 2) innovation covariances:
        # those temporaries are 8x the memory of the scalars they are built from, and at
        # W*R in the hundreds that is the difference between fitting in cache and not.
        dx = frame.pos[..., :, None, 0] - x_c[..., None, :, 0]
        dy = frame.pos[..., :, None, 1] - x_c[..., None, :, 1]
        s00 = P_c[..., None, :, 0, 0] + frame.cov[..., :, None, 0, 0]
        s01 = P_c[..., None, :, 0, 1] + frame.cov[..., :, None, 0, 1]
        s11 = P_c[..., None, :, 1, 1] + frame.cov[..., :, None, 1, 1]
        det = s00 * s11 - s01 * s01
        det = np.where(np.abs(det) < 1e-9, 1e-9, det)
        d2 = (dx * dx * s11 - 2.0 * dx * dy * s01 + dy * dy * s00) / det
        compat = (frame.kind[..., :, None] == kind_c[..., None, :]) & alive_c[..., None, :]
        gated = compat & (d2 < gate) & frame.valid[..., :, None]
        d2 = np.where(gated, d2, np.inf)

        near = (dx * dx + dy * dy) < c.ambiguity_radius**2
        ambiguous = (near & gated).sum(-1) > 1

        slot_ids = np.arange(m)
        free_det = frame.valid.copy()
        free_slot = alive_c.copy()
        for _ in range(2):
            cand = np.where(free_det[..., :, None] & free_slot[..., None, :], d2, np.inf)
            best_slot = np.argmin(cand, axis=-1)
            best_d2 = np.take_along_axis(cand, best_slot[..., None], -1)[..., 0]
            proposes = np.isfinite(best_d2)
            if not proposes.any():
                break
            # Per track, the best of the detections that chose it.
            score = np.where(
                proposes[..., None] & (best_slot[..., None] == slot_ids),
                best_d2[..., None],
                np.inf,
            )
            winner = np.argmin(score, axis=-2)  # (W, R, K)
            has = np.isfinite(np.min(score, axis=-2))
            det_idx = np.arange(d)
            accepted = (
                proposes
                & np.take_along_axis(has, best_slot, -1)
                & (np.take_along_axis(winner, best_slot, -1) == det_idx)
            )
            slot_of_det = np.where(accepted, best_slot, slot_of_det)
            new_det = np.where(has, winner, -1)
            det_of_slot = np.where(has, new_det, det_of_slot)
            free_det &= ~accepted
            free_slot &= det_of_slot < 0
        return slot_of_det, det_of_slot, ambiguous

    def _apply_hits(self, frame, cand, x_c, P_c, det_of_cand, ambiguous) -> None:
        """Kalman update over every matched candidate at once (H = [I 0]), then scattered
        back into the slot arrays."""
        m = det_of_cand >= 0
        if not m.any():
            return
        gi = np.maximum(det_of_cand, 0)
        z = self._take(frame.pos, gi)
        R = self._take(frame.cov, gi)
        amb = np.take_along_axis(ambiguous, gi, axis=-1)

        S = P_c[..., :2, :2] + R
        K = P_c[..., :, :2] @ _inv2x2(S)  # (W, R, M, 4, 2)
        innov = (z - x_c[..., :2])[..., None]
        x_new = np.where(m[..., None], x_c + (K @ innov)[..., 0], x_c)
        P_new = P_c - K @ P_c[..., :2, :]
        P_new = 0.5 * (P_new + np.swapaxes(P_new, -1, -2))
        P_new = np.where(m[..., None, None], P_new, P_c)
        self._put(self.x, cand, x_new)
        self._put(self.P, cand, P_new)

        hits = self._take(self.hits, cand)
        self._put(self.hits, cand, np.where(m, hits + 1, hits))
        lm = self._take(self.last_meas_t, cand)
        self._put(self.last_meas_t, cand, np.where(m, frame.t_capture[..., None], lm))
        pe = self._take(self.p_exist, cand)
        hit_pe = pe + (1.0 - pe) * self._c.p_exist_hit_gain
        hit_pe = np.where(amb, hit_pe * self._c.p_exist_ambiguity_penalty, hit_pe)
        self._put(self.p_exist, cand, np.where(m, np.clip(hit_pe, 0.0, 1.0), pe))

    def _spawn(self, frame: Frame, slot_of_det: np.ndarray) -> None:
        """Unmatched detections take free slots of their own kind; at capacity the
        lowest-confidence track of that kind is evicted."""
        for kind, lo, hi in (
            (int(TargetKind.BALL), 0, self.n_ball),
            (int(TargetKind.ROBOT), self.n_ball, self.cap),
        ):
            want = frame.valid & (slot_of_det < 0) & (frame.kind == kind)
            if not want.any():
                continue
            n_slots = hi - lo
            alive = self.alive[..., lo:hi]
            # Free slots first (lowest index first), then the weakest live ones.
            conf = self._confidence(slice(lo, hi))
            rank_key = np.where(alive, 1.0 + conf, np.arange(n_slots) / (n_slots + 1.0))
            slot_order = np.argsort(rank_key, axis=-1, kind="stable")
            det_order = np.argsort(~want, axis=-1, kind="stable")
            n_take = min(n_slots, want.shape[-1])
            di = det_order[..., :n_take]
            si = slot_order[..., :n_take] + lo
            take = np.take_along_axis(want, di, -1)

            pos = self._take(frame.pos, di)
            cov = self._take(frame.cov, di)
            v0 = 3.0 if kind == int(TargetKind.ROBOT) else 1.0

            new_x = np.zeros((*pos.shape[:-1], _NDIM), FLOAT)
            new_x[..., :2] = pos
            new_P = np.zeros((*pos.shape[:-1], _NDIM, _NDIM), FLOAT)
            new_P[..., :2, :2] = cov
            new_P[..., 2, 2] = v0**2
            new_P[..., 3, 3] = v0**2

            t = take[..., None]
            self._put(self.x, si, np.where(t, new_x, self._take(self.x, si)))
            self._put(self.P, si, np.where(t[..., None], new_P, self._take(self.P, si)))
            self._put(self.kind, si, np.where(take, np.int8(kind), self._take(self.kind, si)))
            self._put(self.alive, si, take | self._take(self.alive, si))
            self._put(self.hits, si, np.where(take, 1, self._take(self.hits, si)))
            self._put(
                self.p_exist, si,
                np.where(take, self._c.p_exist_init, self._take(self.p_exist, si)),
            )
            self._put(
                self.last_meas_t, si,
                np.where(take, frame.t_capture[..., None], self._take(self.last_meas_t, si)),
            )
            uni = np.full((*si.shape, self._c.n_identities), 1.0 / self._c.n_identities, FLOAT)
            self._put(self.identity, si, np.where(t, uni, self._take(self.identity, si)))

    @staticmethod
    def _take(arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Gather along the SLOT axis for a (W, R, K, ...) array with (W, R, n) indices."""
        extra = arr.ndim - idx.ndim
        return np.take_along_axis(arr, idx.reshape(*idx.shape, *([1] * extra)), axis=idx.ndim - 1)

    @staticmethod
    def _put(arr: np.ndarray, idx: np.ndarray, vals: np.ndarray) -> None:
        extra = arr.ndim - idx.ndim
        np.put_along_axis(arr, idx.reshape(*idx.shape, *([1] * extra)), vals, axis=idx.ndim - 1)

    # -- identity -------------------------------------------------------------------------

    def _decay_identity(self, dt) -> None:
        c = self._c
        if c.identity_forget_tau <= 0:
            return
        a = np.exp(-dt / c.identity_forget_tau)[..., None, None]
        m = (self.alive & (self.kind == TargetKind.ROBOT))[..., None]
        blended = a * self.identity + (1.0 - a) / c.n_identities
        self.identity = np.where(m, blended, self.identity)

    def _smear_confusable_identities(self, dt) -> None:
        """Blend identity between robot tracks close enough to have swapped. Occlusion does
        not destroy identity; ambiguous association does."""
        c = self._c
        lo = self.n_ball
        idn = self.identity[..., lo:, :]
        live = (self.alive[..., lo:] & (self.kind[..., lo:] == TargetKind.ROBOT))[..., None]
        p = self.x[..., lo:, :2]
        d = np.linalg.norm(p[..., :, None, :] - p[..., None, :, :], axis=-1)
        pair = live[..., 0][..., :, None] & live[..., 0][..., None, :]
        pair &= (d < c.identity_swap_radius) & ~np.eye(d.shape[-1], dtype=bool)
        w = np.clip(c.identity_swap_gain * dt[..., None, None] * (1.0 - d / c.identity_swap_radius),
                    0.0, 0.5)
        w = np.where(pair, w, 0.0)
        # One symmetric blend pass over all pairs at once; the scalar version applies the
        # same weights sequentially, which differs only at third order in w.
        keep = 1.0 - w.sum(-1)
        self.identity[..., lo:, :] = np.where(
            live, keep[..., None] * idn + w @ idn, idn
        )

    def _resolve_identity_conflicts(self, iters: int = 2) -> None:
        """Sinkhorn-ish push toward doubly stochastic: identifying a robot in one place is
        evidence against it being elsewhere."""
        lo = self.n_ball
        live = (self.alive[..., lo:] & (self.kind[..., lo:] == TargetKind.ROBOT))[..., None]
        M = np.where(live, self.identity[..., lo:, :], 0.0)
        for _ in range(iters):
            M = M / np.maximum(M.sum(-2, keepdims=True), 1e-9)
            M = M / np.maximum(M.sum(-1, keepdims=True), 1e-9)
        self.identity[..., lo:, :] = np.where(live, M, self.identity[..., lo:, :])

    # -- misses, pruning, readout ---------------------------------------------------------

    def _apply_negative_information(self, p_detect, hit, cand) -> None:
        """A track we SHOULD have seen and did not is evidence of absence, weighted by how
        likely seeing it was. All three arrays are in candidate space."""
        pe = self._take(self.p_exist, cand)
        miss = self._take(self.alive, cand) & ~hit & (p_detect > 0.0)
        self._put(
            self.p_exist,
            cand,
            np.where(miss, np.maximum(pe * (1.0 - p_detect), self._c.p_exist_floor), pe),
        )

    def suppress_region(self, center: np.ndarray, radius: float, kind: int) -> None:
        """Crush existence where the ego knows the floor is empty — its own intake mouth."""
        d = np.linalg.norm(self.x[..., :2] - np.asarray(center)[..., None, :], axis=-1)
        hit = self.alive & (self.kind == kind) & (d < radius)
        self.p_exist = np.where(hit, self._c.p_exist_floor, self.p_exist)

    def _confidence(self, sl: slice = slice(None), P: np.ndarray | None = None) -> np.ndarray:
        Pm = self.P if P is None else P
        var = 0.5 * (Pm[..., sl, 0, 0] + Pm[..., sl, 1, 1])
        loc = 1.0 / (1.0 + var / (self._c.conf_ref_sigma**2))
        return self.p_exist[..., sl] * loc

    def prune(self) -> None:
        c = self._c
        age = self.t_belief[..., None] - self.last_meas_t
        is_robot = self.kind == TargetKind.ROBOT
        max_coast = np.where(is_robot, c.max_coast_robot_s, c.max_coast_s)
        dead = self.alive & (
            (age > max_coast)
            | (self._confidence() < c.prune_confidence)
            | ((self.hits < c.confirm_hits) & (age > c.tentative_max_age_s))
        )
        self.alive = self.alive & ~dead
        self.kind = np.where(dead, np.int8(-1), self.kind)

    def snapshot(self, t_now: float) -> BatchedBelief:
        """Belief extrapolated to now on a throwaway copy, so the reported covariance
        carries the cost of covering the perception latency."""
        dt = np.maximum(0.0, t_now - self.t_belief)[..., None]
        x, P = self._predict(self.x, self.P, dt, self.kind, self.alive)
        return BatchedBelief(
            t=t_now,
            pos=x[..., :2],
            vel=x[..., 2:],
            conf=np.where(self.alive, self._confidence(P=P), 0.0),
            age=t_now - self.last_meas_t,
            kind=self.kind,
            alive=self.alive,
            identity=self.identity,
        )


class BatchedBeliefPipeline:
    """Sensor -> tracker for W x R agents. Same order of operations as the scalar pipeline:
    retrodict to the exposure time once, then fold in every camera that fired this tick."""

    def __init__(
        self,
        worlds: int,
        robots: int,
        ego: np.ndarray,
        field_length: float,
        field_width: float,
        config: BeliefConfig | None = None,
        mounts: list[_Mount] | None = None,
        n_candidates: int = 48,
        **sensor_kwargs,
    ) -> None:
        cfg = config or BeliefConfig()
        self.config = cfg
        self.w, self.r = int(worlds), int(robots)
        self.field_length = float(field_length)
        self.field_width = float(field_width)
        self.sensor = BatchedSensorModel(
            worlds, robots, ego, cfg.sensor, mounts=mounts, **sensor_kwargs
        )
        self.tracker = BatchedTracker(worlds, robots, cfg.tracker, n_candidates=n_candidates)

    def reset(self, t: float = 0.0) -> None:
        self.sensor.reset(t)
        self.tracker.reset(t)

    def _drop_off_field(self, frame: Frame) -> None:
        """Field geometry is known exactly on the real robot, so a track behind the wall is
        noise nobody has to reason about — and rear-camera false positives land there."""
        m = self.config.encoder.off_field_margin
        x, y = frame.pos[..., 0], frame.pos[..., 1]
        frame.valid &= (
            (x > -m) & (x < self.field_length + m) & (y > -m) & (y < self.field_width + m)
        )

    def step(
        self,
        t: float,
        dt: float,
        robot_pose: np.ndarray,
        robot_z: np.ndarray,
        fuel_pos: np.ndarray,
        fuel_in_play: np.ndarray,
        rng: np.random.Generator,
    ) -> BatchedBelief:
        t_capture, frames = self.sensor.observe(
            t, dt, robot_pose, robot_z, fuel_pos, fuel_in_play, rng
        )
        self.tracker.predict_to(t_capture)
        pose_h = robot_pose[:, None]
        z_h = robot_z[:, None]
        for cam, frame in enumerate(frames):
            if not frame.frame_valid.any():
                continue
            self._drop_off_field(frame)
            cam_xy = self.sensor.camera_xy(cam, pose_h, z_h)
            # Negative information is asked for on the SAME near-camera subset association
            # runs on: a track outside the camera's range has p_detect 0 anyway, so
            # evaluating the frustum for all 228 slots is work with a known answer.
            cand = self.tracker.candidate_slots(cam_xy)
            xy = self.tracker._take(self.tracker.x[..., :2], cand)  # noqa: SLF001
            kind = np.take_along_axis(self.tracker.kind, cand, -1)
            p_det = self.sensor.p_detect_at(cam, xy, pose_h, z_h)
            p_det = np.where(
                frame.frame_valid[..., None] & (kind == TargetKind.BALL), p_det, 0.0
            )
            self.tracker.update(frame, cam_xy, p_det, cand)
        self.tracker.prune()  # quiet ticks still age tracks out
        return self.tracker.snapshot(t)
