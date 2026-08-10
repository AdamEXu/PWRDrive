"""The belief layer, batched over (worlds x ego robots).

`pipeline.BeliefPipeline` is one agent's perception chain and runs at ~1.3 k robot-steps/s
against `sim2d`'s ~830 k. That gap, not the renderer, is what decides whether a policy can
be trained against a perception-shaped observation at all (docs/perception_readiness.md §2),
and closing it means carrying a leading batch shape through the frustum tests, the
association and the track allocation. This module is that rewrite; the scalar path stays as
the reference implementation and as the thing that runs on the robot.

Everything here is shaped `(W, R, ...)` — W worlds, R ego robots per world — and every
Python loop that remains is over a FIXED, SMALL entity count: four cameras, six occluders,
four filter components. Never over agents. Ground truth arrives with a world axis only,
`(W, N, ...)` and `(W, P, ...)`, and the ego index `(W, R)` selects each agent's own pose
out of it, so agents sharing a world share their truth arrays.

At batch widths that matter this layer is bound by how numpy walks memory, not by flops,
and three measured facts drive most of the structure here (docs/perception_readiness.md
§2.1 has the numbers and the before/after table):

* Component-major beats element-major. `P` is (4, 4, W, R, K), not (W, R, K, 4, 4), because
  `P[..., 0, :]` on the latter is a stride-16 read that numpy evaluates 18x slower than the
  same data contiguous.
* Flat 1-D fancy indexing beats `take_along_axis` on the slot axis by ~6x, and by ~5x again
  when twenty filter planes are gathered in one operation instead of twenty.
* A broadcast outer product whose trailing axis is six long runs ~10x below its contiguous
  equivalent; looping the six is ~3x faster than writing the wide shape.

A camera no agent is due for is skipped rather than rendered and discarded, so a tick's cost
tracks the shutter, not the tick rate.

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


@dataclass
class _Truth:
    """One tick's ground truth, component-major, shared by every camera.

    The agent axis (`A` below) is 1 when all agents read the same history frame and R when
    their latencies disagree; every consumer broadcasts over it either way.
    """

    rx: np.ndarray  # (W, A, N)
    ry: np.ndarray
    ryaw: np.ndarray
    rz: np.ndarray
    bx: np.ndarray  # (W, A, P)
    by: np.ndarray
    bz: np.ndarray
    blive: np.ndarray
    ego: np.ndarray  # (W, R)

    def __post_init__(self) -> None:
        self.n_robots = self.rx.shape[-1]
        self.ex, self.ey, self.eyaw = (self._ego_of(p) for p in (self.rx, self.ry, self.ryaw))
        self.ez = self._ego_of(self.rz)
        self.nself = np.arange(self.n_robots) != self.ego[..., None]
        self.rz_top = self.rz + 0.25

    def _ego_of(self, plane: np.ndarray) -> np.ndarray:
        """(W, R) — each agent's own component out of a (W, A, N) truth plane."""
        if plane.shape[1] == 1:
            return np.take_along_axis(plane[:, 0], self.ego, 1)
        return np.take_along_axis(plane, self.ego[..., None], 2)[..., 0]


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
        self._ego_err = np.zeros((self.w, self.r, 3), FLOAT)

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
        sig = np.array([c.ego_pos_sigma, c.ego_pos_sigma, c.ego_yaw_sigma], FLOAT)
        draw = rng.standard_normal((self.w, self.r, 3), dtype=FLOAT)
        self._ego_err = (a * self._ego_err + b * sig * draw).astype(FLOAT, copy=False)

    # -- truth history -------------------------------------------------------------------

    def _push_history(self, t, robot_pose, robot_z, fuel_pos, fuel_visible) -> None:
        # Component-major and contiguous: every consumer wants one component over all
        # targets, and `fuel_pos[..., 0]` on the caller's (W, P, 3) is a stride-3 read of a
        # float64 array, which is the slowest possible way to feed a ufunc.
        self._hist.append(
            (
                t,
                np.ascontiguousarray(np.moveaxis(robot_pose, -1, 0), FLOAT),
                np.ascontiguousarray(robot_z, FLOAT),
                np.ascontiguousarray(np.moveaxis(fuel_pos, -1, 0), FLOAT),
                np.ascontiguousarray(fuel_visible, bool),
            )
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
        truth = self._truth_at(hidx)

        # A camera nobody is due for contributes nothing: the tracker already skips it
        # (`frame_valid` is false everywhere), so rendering it was work with a known
        # answer. With a uniform `per_camera_hz` the whole batch shares a schedule and
        # ~40% of camera-ticks are idle.
        frames = [
            self._render_frame(t_capture, c, due[..., c], truth, rng)
            if due[..., c].any()
            else self._empty_frame(truth.n_robots)
            for c in range(self.n_cams)
        ]
        return t_capture, frames

    def _truth_at(self, hidx: np.ndarray) -> _Truth:
        """Per-tick ground truth shared by all four cameras, component-major.

        The agent axis is 1 when every agent reads the same history frame — the case a
        uniform `latency_s` gives — so the 504-ball arrays stay (W, 1, P) and broadcast
        into the per-agent geometry instead of being materialised R times.
        """
        if int(hidx.max()) == int(hidx.min()):
            _, pose_p, z_p, fuel_p, vis_p = self._hist[int(hidx.flat[0])]
            pose_p, z_p = pose_p[:, :, None, :], z_p[:, None, :]
            fuel_p, vis_p = fuel_p[:, :, None, :], vis_p[:, None, :]
        else:
            wi = np.arange(self.w)[:, None]
            pose_p = np.stack([h[1] for h in self._hist], 1)[:, hidx, wi]
            z_p = np.stack([h[2] for h in self._hist])[hidx, wi]
            fuel_p = np.stack([h[3] for h in self._hist], 1)[:, hidx, wi]
            vis_p = np.stack([h[4] for h in self._hist])[hidx, wi]
        return _Truth(
            rx=pose_p[0], ry=pose_p[1], ryaw=pose_p[2], rz=z_p,
            bx=fuel_p[0], by=fuel_p[1], bz=fuel_p[2], blive=vis_p,
            ego=self.ego,
        )

    def _det_width(self, n_robots: int) -> int:
        return self.d_ball + n_robots + self.d_fp

    def _empty_frame(self, n_robots: int = 1) -> Frame:
        d = self._det_width(n_robots)
        return Frame(
            t_capture=np.zeros((self.w, self.r), FLOAT),
            pos=np.zeros((self.w, self.r, d, 2), FLOAT),
            cov=np.zeros((self.w, self.r, d, 2, 2), FLOAT),
            kind=np.zeros((self.w, self.r, d), np.int8),
            valid=np.zeros((self.w, self.r, d), bool),
            frame_valid=np.zeros((self.w, self.r), bool),
        )

    def _empty_frames(self, n_robots: int = 1) -> list[Frame]:
        return [self._empty_frame(n_robots) for _ in range(self.n_cams)]

    # -- geometry ------------------------------------------------------------------------

    def camera_pose(self, cam: int, tr: _Truth, err=None):
        """(cx, cy, cz, cyaw), each (W, R). `err=None` gives the TRUE pose, which is what
        the camera SEES; the drifted pose is what detections are back-projected through."""
        m = self._m
        x, y, yaw = tr.ex, tr.ey, tr.eyaw
        if err is not None:
            x, y, yaw = x + err[..., 0], y + err[..., 1], yaw + err[..., 2]
        c, s = np.cos(yaw), np.sin(yaw)
        return (
            x + c * m["x"][cam] - s * m["y"][cam],
            y + s * m["x"][cam] + c * m["y"][cam],
            (tr.ez - self._body_hz) + m["z"][cam],
            yaw + m["yaw"][cam],
        )

    def _geometry(self, cam, cx, cy, cz, cyaw, tx, ty, tz):
        """(in_fov, range), both (W, R, T). Occlusion is the other expensive half and runs
        on a near-field subset; bearing is only needed for what actually gets measured, so
        `_bearing` is a separate call on the selected targets.

        No arctan2 here, on purpose. Both FOV tests are cone memberships, and comparing a
        tangent against a ratio decides them exactly: |bearing| < hfov/2 is |lat| <
        fwd*tan(hfov/2), and |elev + pitch| < vfov/2 is a two-sided bound on dz/range. Over
        a 504-ball pool the two arctan2 calls this replaces were the whole frame's cost —
        the scalar model dodged them by compacting to the ~10% that pass, which a
        rectangular batch cannot do.

        Target components arrive as (W, A, T) planes with A either 1 or R; when the batch
        shares a history frame the 504-ball arrays stay (W, 1, P) and broadcast into the
        per-agent result instead of being materialised R times over.
        """
        m = self._m
        dx = tx - cx[..., None]
        dy = ty - cy[..., None]
        cyaw_c, cyaw_s = np.cos(cyaw)[..., None], np.sin(cyaw)[..., None]
        fwd = dx * cyaw_c + dy * cyaw_s
        lat = dy * cyaw_c - dx * cyaw_s
        rng_h = np.sqrt(fwd * fwd + lat * lat)
        t_h = math.tan(m["hfov"][cam] / 2.0)
        lo = math.tan(-m["vfov"][cam] / 2.0 - m["pitch"][cam])
        hi = math.tan(m["vfov"][cam] / 2.0 - m["pitch"][cam])
        dz = tz - cz[..., None]
        r_safe = np.maximum(rng_h, 1e-6)
        in_fov = (
            (fwd > 0.0)
            & (rng_h < self._c.max_range)
            & (np.abs(lat) < fwd * t_h)
            & (dz > r_safe * lo)
            & (dz < r_safe * hi)
        )
        return in_fov, rng_h

    def _bearing(self, cx, cy, cyaw, tx, ty):
        dx = tx - cx[..., None]
        dy = ty - cy[..., None]
        cyaw_c, cyaw_s = np.cos(cyaw)[..., None], np.sin(cyaw)[..., None]
        return np.arctan2(dy * cyaw_c - dx * cyaw_s, dx * cyaw_c + dy * cyaw_s)

    def _occluded(self, cx, cy, tx, ty, ox, oy, occ_valid, self_radius):
        """Blocked by a nearer bumper disc. `occ_valid` masks the ego out of its own
        occluder set.

        The loop is over OCCLUDERS — six robots, a fixed roster — not over agents. Written
        as a (W, R, T, O) outer product this runs at ~1 G element/s: the trailing axis is
        six long, which is too short a run for numpy to vectorise across, and the same
        arithmetic on contiguous (W, R, T) arrays measures 10 G/s. Six passes of the short
        form beat one pass of the wide one by ~3x and allocate nothing (W, R, T, O)-sized.
        """
        rad2 = self._c.robot_occluder_radius**2
        r2 = self_radius**2
        sx = tx - cx[..., None]
        sy = ty - cy[..., None]
        inv_len2 = 1.0 / np.maximum(sx * sx + sy * sy, 1e-9)
        out = np.zeros(sx.shape, bool)
        for o in range(ox.shape[-1]):
            ox_o, oy_o = ox[..., o, None], oy[..., o, None]
            rx = ox_o - cx[..., None]
            ry = oy_o - cy[..., None]
            t = (sx * rx + sy * ry) * inv_len2
            t_cl = np.clip(t, 0.0, 1.0)
            px = rx - t_cl * sx
            py = ry - t_cl * sy
            dox = ox_o - tx
            doy = oy_o - ty
            out |= (
                (px * px + py * py < rad2)
                & (np.abs(t - 0.5) < 0.48)
                & (dox * dox + doy * doy > r2)
                & occ_valid[..., o, None]
            )
        return out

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

    def _measure(self, r_true, bearing_true, cxe, cye, yaw_est, rng, shape):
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
        ct, st = np.cos(theta), np.sin(theta)
        pos = np.stack([cxe[..., None] + r_meas * ct, cye[..., None] + r_meas * st], axis=-1)
        var_along = sigma_r**2
        var_cross = (r_meas * sigma_b) ** 2
        ego_var = c.ego_pos_sigma**2
        cov = np.empty((*shape, 2, 2), FLOAT)
        cov[..., 0, 0] = var_along * ct**2 + var_cross * st**2 + ego_var
        cov[..., 1, 1] = var_along * st**2 + var_cross * ct**2 + ego_var
        cov[..., 0, 1] = cov[..., 1, 0] = (var_along - var_cross) * ct * st
        return pos.astype(FLOAT, copy=False), cov

    def _render_frame(self, t_capture, cam, due, tr: _Truth, rng) -> Frame:
        c = self._c
        cxt, cyt, czt, yawt = self.camera_pose(cam, tr)
        cxe, cye, _, yawe = self.camera_pose(cam, tr, self._ego_err)

        b_fov_all, b_rng_all = self._geometry(cam, cxt, cyt, czt, yawt, tr.bx, tr.by, tr.bz)
        b_fov_all = b_fov_all & tr.blive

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
        bshape = b_fov_all.shape
        b_x = np.take_along_axis(np.broadcast_to(tr.bx, bshape), sel, -1)
        b_y = np.take_along_axis(np.broadcast_to(tr.by, bshape), sel, -1)
        b_bear = self._bearing(cxt, cyt, yawt, b_x, b_y)

        b_blocked = (
            self._occluded(cxt, cyt, b_x, b_y, tr.rx, tr.ry, tr.nself, _BALL_RADIUS) & b_fov
        )
        r_fov, r_rng = self._geometry(cam, cxt, cyt, czt, yawt, tr.rx, tr.ry, tr.rz_top)
        r_bear = self._bearing(cxt, cyt, yawt, tr.rx, tr.ry)
        r_fov = r_fov & tr.nself
        r_blocked = (
            self._occluded(cxt, cyt, tr.rx, tr.ry, tr.rx, tr.ry, tr.nself, 0.45) & r_fov
        )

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
        b_pos, b_cov = self._measure(b_r, b_b, cxe, cye, yawe, rng, b_r.shape)

        r_pos, r_cov = self._measure(r_rng, r_bear, cxe, cye, yawe, rng, r_rng.shape)

        # A policy that has never seen a false positive will chase them on the field.
        n_fp = rng.poisson(c.false_positive_per_frame, size=(self.w, self.r))
        fp_ok = np.arange(self.d_fp) < n_fp[..., None]
        fp_r = rng.uniform(0.8, c.max_range, size=(self.w, self.r, self.d_fp))
        fp_b = rng.uniform(
            -self._m["hfov"][cam] / 2.0, self._m["hfov"][cam] / 2.0,
            size=(self.w, self.r, self.d_fp),
        )
        fp_pos, fp_cov = self._measure(fp_r, fp_b, cxe, cye, yawe, rng, fp_r.shape)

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

    def current_truth(self, robot_pose: np.ndarray, robot_z: np.ndarray) -> _Truth:
        """Truth at `t_now` rather than at exposure — what the tracker's own bookkeeping
        (where each camera is, what it should have seen) is entitled to know."""
        pose_p = np.ascontiguousarray(np.moveaxis(robot_pose, -1, 0), FLOAT)
        empty = np.zeros((self.w, 1, 0), FLOAT)
        return _Truth(
            rx=pose_p[0][:, None], ry=pose_p[1][:, None], ryaw=pose_p[2][:, None],
            rz=np.ascontiguousarray(robot_z, FLOAT)[:, None],
            bx=empty, by=empty, bz=empty, blive=empty.astype(bool),
            ego=self.ego,
        )

    def p_detect_at(self, cam: int, cam_pose, tx, ty, tr: _Truth) -> np.ndarray:
        """Negative information: P(this camera detects a ball at (tx, ty)) per agent.

        The scalar model hands the tracker a closure over the frame's geometry; batched,
        the tracker asks for the whole (W, R, K) map at once."""
        cx, cy, cz, yaw = cam_pose
        in_fov, rng_h = self._geometry(cam, cx, cy, cz, yaw, tx, ty, _BALL_RADIUS)
        blocked = self._occluded(cx, cy, tx, ty, tr.rx, tr.ry, tr.nself, _BALL_RADIUS)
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


class BatchedTracker:
    """Multi-target tracker over (W, R) agents with K fixed slots each.

    Slots are partitioned by kind — `[0, max_ball_tracks)` for balls, the rest for robots —
    so allocation never has to search across kinds and a full ball pool cannot starve robot
    tracking. Ball and robot slots are also associated separately, which is what keeps the
    (W, R, D, K) gate matrix from being 220 columns wide for a robot detection.

    Filter state is COMPONENT-MAJOR: `x` is (4, W, R, K) and `P` is (4, 4, W, R, K), so
    every reference to one component is a contiguous (W, R, K) array. In the natural
    (W, R, K, 4, 4) layout `P[..., 0, :]` is a stride-16 read, which numpy evaluates at
    0.5 G element/s against 9.2 G/s for the same data contiguous; `_predict` and the Kalman
    update are nothing but such references, so the layout is worth ~18x on them.

    Gathers use flat absolute offsets rather than `np.take_along_axis`, which at these
    shapes costs 96 us against 15 us for the identical 1-D fancy index, and lets all 20
    filter planes be gathered in one indexing operation instead of twenty.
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
        self.x = np.zeros((_NDIM, *s), FLOAT)
        self.P = np.zeros((_NDIM, _NDIM, *s), FLOAT)
        self.p_exist = np.zeros(s, FLOAT)
        self.kind = np.full(s, -1, np.int8)
        self.alive = np.zeros(s, bool)
        self.hits = np.zeros(s, np.int32)
        self.last_meas_t = np.zeros(s, FLOAT)
        self.identity = np.full((*s, self._c.n_identities), 1.0 / self._c.n_identities, FLOAT)
        self.t_belief = np.zeros((self.w, self.r), FLOAT)
        self._base = (np.arange(self.w * self.r) * self.cap).reshape(self.w, self.r, 1)

    def reset(self, t: float = 0.0) -> None:
        self.alive[:] = False
        self.kind[:] = -1
        self.p_exist[:] = 0.0
        self.hits[:] = 0
        self.x[:] = 0.0
        self.P[:] = 0.0
        self.identity[:] = 1.0 / self._c.n_identities
        self.t_belief[:] = t

    # -- slot-axis gather / scatter -------------------------------------------------------

    def _fidx(self, slots: np.ndarray) -> np.ndarray:
        """Flat offsets into the slot axis of any (..., W, R, K) state array."""
        return (slots + self._base).ravel()

    def _gather(self, arr: np.ndarray, fidx: np.ndarray, n: int) -> np.ndarray:
        lead = arr.shape[: arr.ndim - 3]
        return arr.reshape(*lead, -1)[..., fidx].reshape(*lead, self.w, self.r, n)

    def _scatter(self, arr: np.ndarray, fidx: np.ndarray, vals: np.ndarray) -> None:
        # The write goes through a reshape, which is a VIEW only while `arr` is contiguous —
        # on a non-contiguous array numpy reshapes into a copy and this silently writes
        # nowhere. Every state array is allocated contiguous and is only ever replaced
        # wholesale by a contiguous result (`np.empty_like`, `np.where`); keep it that way.
        lead = arr.shape[: arr.ndim - 3]
        arr.reshape(*lead, -1)[..., fidx] = vals.reshape(*lead, -1)

    @staticmethod
    def _take_det(arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Gather along the DETECTION axis of a (W, R, D, ...) frame array. D is ~22, so
        these stay on `take_along_axis` — the flat form only pays off on the slot axis."""
        extra = arr.ndim - idx.ndim
        return np.take_along_axis(arr, idx.reshape(*idx.shape, *([1] * extra)), axis=2)

    # -- motion model --------------------------------------------------------------------

    def _predict(self, x, P, dt, kind, alive):
        """Damped CV. `dt` is (W, R, 1); a zero or negative dt leaves the slot alone."""
        c = self._c
        g, d, move, is_robot = self._gain_decay(dt, kind, alive)

        x_new = np.empty_like(x)
        x_new[0] = x[0] + g * x[2]
        x_new[1] = x[1] + g * x[3]
        x_new[2] = d * x[2]
        x_new[3] = d * x[3]

        # F P F^T for F = [[1,0,g,0],[0,1,0,g],[0,0,d,0],[0,0,0,d]], written out: the
        # einsum form is 16x the flops for a matrix that is 3/4 zeros.
        FP = np.empty_like(P)
        FP[0] = P[0] + g * P[2]
        FP[1] = P[1] + g * P[3]
        FP[2] = d * P[2]
        FP[3] = d * P[3]
        P_new = np.empty_like(P)
        P_new[:, 0] = FP[:, 0] + g * FP[:, 2]
        P_new[:, 1] = FP[:, 1] + g * FP[:, 3]
        P_new[:, 2] = d * FP[:, 2]
        P_new[:, 3] = d * FP[:, 3]

        s2 = c.robot_accel_sigma**2
        q_pp = np.where(is_robot, s2 * dt**4 / 4.0, (c.ball_pos_rw**2) * dt)
        q_pv = np.where(is_robot, s2 * dt**3 / 2.0, 0.0)
        q_vv = np.where(is_robot, s2 * dt**2, (c.ball_vel_rw**2) * dt)
        q_pp, q_pv, q_vv = (np.where(move, q, 0.0) for q in (q_pp, q_pv, q_vv))
        P_new[0, 0] += q_pp
        P_new[1, 1] += q_pp
        P_new[2, 2] += q_vv
        P_new[3, 3] += q_vv
        P_new[0, 2] += q_pv
        P_new[2, 0] += q_pv
        P_new[1, 3] += q_pv
        P_new[3, 1] += q_pv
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

        Only five of the twenty filter planes decide association (the position block), so
        only those are gathered here; the rest are gathered once the matched set is known
        and is at most D wide rather than `n_candidates` wide.
        """
        cand = self.candidate_slots(cam_xy) if cand is None else cand
        m = cand.shape[-1]
        fc = self._fidx(cand)
        x0 = self._gather(self.x[0], fc, m)
        x1 = self._gather(self.x[1], fc, m)
        p00 = self._gather(self.P[0, 0], fc, m)
        p01 = self._gather(self.P[0, 1], fc, m)
        p11 = self._gather(self.P[1, 1], fc, m)
        kind_c = self._gather(self.kind, fc, m)
        alive_c = self._gather(self.alive, fc, m)
        slot_of_det, det_of_cand, ambiguous = self._associate(
            frame, x0, x1, p00, p01, p11, kind_c, alive_c
        )
        self._apply_hits(frame, cand, det_of_cand, ambiguous)
        self._spawn(frame, slot_of_det)
        if p_detect is not None:
            self._apply_negative_information(p_detect, det_of_cand >= 0, fc, m, alive_c)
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
        nb = self.n_ball
        dx = self.x[0, ..., :nb] - cam_xy[..., 0, None]
        dy = self.x[1, ..., :nb] - cam_xy[..., 1, None]
        key = np.where(self.alive[..., :nb], dx * dx + dy * dy, np.inf)
        m = min(self.n_candidates, nb)
        balls = np.argpartition(key, min(m, nb - 1), axis=-1)[..., :m]
        robots = np.broadcast_to(
            np.arange(nb, self.cap), (*balls.shape[:-1], self.cap - nb)
        )
        return np.concatenate([balls, robots], axis=-1)

    def _associate(self, frame: Frame, x0, x1, p00, p01, p11, kind_c, alive_c):
        """Mutual-best over two rounds, and it is mutual-best rather than a sequential
        greedy sweep because a sweep is a Python loop over detections.

        Round 1: every free detection proposes to its lowest-Mahalanobis free track; every
        track accepts its lowest-Mahalanobis suitor. Round 2 re-offers the detections whose
        first choice was taken. For separated targets this is exactly what the greedy sweep
        produces; the two differ only where several detections gate to one track, which is
        the case `ambiguous` already flags.

        -> (slot_of_det (W, R, D), det_of_slot (W, R, M), ambiguous (W, R, D)), -1 unmatched.
        """
        c = self._c
        gate = c.gate_mahalanobis**2
        d = frame.pos.shape[-2]
        m = x0.shape[-1]
        slot_of_det = np.full((self.w, self.r, d), -1, np.int64)
        det_of_slot = np.full((self.w, self.r, m), -1, np.int64)

        # Closed form rather than assembling (W, R, D, K, 2, 2) innovation covariances:
        # those temporaries are 8x the memory of the scalars they are built from, and at
        # W*R in the hundreds that is the difference between fitting in cache and not.
        dx = frame.pos[..., :, None, 0] - x0[..., None, :]
        dy = frame.pos[..., :, None, 1] - x1[..., None, :]
        s00 = p00[..., None, :] + frame.cov[..., :, None, 0, 0]
        s01 = p01[..., None, :] + frame.cov[..., :, None, 0, 1]
        s11 = p11[..., None, :] + frame.cov[..., :, None, 1, 1]
        det = s00 * s11 - s01 * s01
        det = np.where(np.abs(det) < 1e-9, 1e-9, det)
        dxx, dyy = dx * dx, dy * dy
        d2 = (dxx * s11 - 2.0 * dx * dy * s01 + dyy * s00) / det
        compat = (frame.kind[..., :, None] == kind_c[..., None, :]) & alive_c[..., None, :]
        gated = compat & (d2 < gate) & frame.valid[..., :, None]
        d2 = np.where(gated, d2, np.inf)

        near = (dxx + dyy) < c.ambiguity_radius**2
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
            winner = np.argmin(score, axis=-2)  # (W, R, M)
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

    def _apply_hits(self, frame, cand, det_of_cand, ambiguous) -> None:
        """Kalman update (H = [I 0]) over the matched slots only.

        At most D of the `n_candidates` slots can be matched — one per detection — so the
        twenty filter planes are gathered for a D-wide set rather than a candidate-wide
        one. That is the whole reason association gathers only the position block.
        """
        matched = det_of_cand >= 0
        if not matched.any():
            return
        nd = min(frame.pos.shape[-2], cand.shape[-1])
        sel = np.argsort(~matched, axis=-1, kind="stable")[..., :nd]
        slots = np.take_along_axis(cand, sel, -1)
        m = np.take_along_axis(matched, sel, -1)
        gi = np.maximum(np.take_along_axis(det_of_cand, sel, -1), 0)

        fs = self._fidx(slots)
        x_c = self._gather(self.x, fs, nd)
        P_c = self._gather(self.P, fs, nd)
        z0 = self._take_det(frame.pos[..., 0], gi)
        z1 = self._take_det(frame.pos[..., 1], gi)
        r00 = self._take_det(frame.cov[..., 0, 0], gi)
        r01 = self._take_det(frame.cov[..., 0, 1], gi)
        r11 = self._take_det(frame.cov[..., 1, 1], gi)
        amb = np.take_along_axis(ambiguous, gi, axis=-1)

        s00 = P_c[0, 0] + r00
        s01 = P_c[0, 1] + r01
        s11 = P_c[1, 1] + r11
        sdet = s00 * s11 - s01 * s01
        sdet = np.where(np.abs(sdet) < 1e-9, 1e-9, sdet)
        i00, i01, i11 = s11 / sdet, -s01 / sdet, s00 / sdet
        K = [
            (P_c[i, 0] * i00 + P_c[i, 1] * i01, P_c[i, 0] * i01 + P_c[i, 1] * i11)
            for i in range(_NDIM)
        ]

        n0 = z0 - x_c[0]
        n1 = z1 - x_c[1]
        x_new = np.empty_like(x_c)
        for i in range(_NDIM):
            x_new[i] = np.where(m, x_c[i] + K[i][0] * n0 + K[i][1] * n1, x_c[i])
        P_new = np.empty_like(P_c)
        for i in range(_NDIM):
            for j in range(_NDIM):
                P_new[i, j] = P_c[i, j] - (K[i][0] * P_c[0, j] + K[i][1] * P_c[1, j])
        P_new = 0.5 * (P_new + np.swapaxes(P_new, 0, 1))
        P_new = np.where(m, P_new, P_c)
        self._scatter(self.x, fs, x_new)
        self._scatter(self.P, fs, P_new)

        hits = self._gather(self.hits, fs, nd)
        self._scatter(self.hits, fs, np.where(m, hits + 1, hits))
        lm = self._gather(self.last_meas_t, fs, nd)
        self._scatter(self.last_meas_t, fs, np.where(m, frame.t_capture[..., None], lm))
        pe = self._gather(self.p_exist, fs, nd)
        hit_pe = pe + (1.0 - pe) * self._c.p_exist_hit_gain
        hit_pe = np.where(amb, hit_pe * self._c.p_exist_ambiguity_penalty, hit_pe)
        self._scatter(self.p_exist, fs, np.where(m, np.clip(hit_pe, 0.0, 1.0), pe))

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
            fs = self._fidx(si)

            z0 = self._take_det(frame.pos[..., 0], di)
            z1 = self._take_det(frame.pos[..., 1], di)
            r00 = self._take_det(frame.cov[..., 0, 0], di)
            r01 = self._take_det(frame.cov[..., 0, 1], di)
            r11 = self._take_det(frame.cov[..., 1, 1], di)
            v0 = 3.0 if kind == int(TargetKind.ROBOT) else 1.0

            x_c = self._gather(self.x, fs, n_take)
            P_c = self._gather(self.P, fs, n_take)
            new_x = np.zeros_like(x_c)
            new_x[0], new_x[1] = z0, z1
            new_P = np.zeros_like(P_c)
            new_P[0, 0], new_P[1, 1] = r00, r11
            new_P[0, 1] = new_P[1, 0] = r01
            new_P[2, 2] = new_P[3, 3] = v0**2
            self._scatter(self.x, fs, np.where(take, new_x, x_c))
            self._scatter(self.P, fs, np.where(take, new_P, P_c))

            self._scatter(
                self.kind, fs,
                np.where(take, np.int8(kind), self._gather(self.kind, fs, n_take)),
            )
            self._scatter(self.alive, fs, take | self._gather(self.alive, fs, n_take))
            self._scatter(
                self.hits, fs, np.where(take, 1, self._gather(self.hits, fs, n_take))
            )
            self._scatter(
                self.p_exist, fs,
                np.where(take, self._c.p_exist_init, self._gather(self.p_exist, fs, n_take)),
            )
            self._scatter(
                self.last_meas_t, fs,
                np.where(
                    take, frame.t_capture[..., None], self._gather(self.last_meas_t, fs, n_take)
                ),
            )
            if kind == int(TargetKind.ROBOT):
                # Ball slots and robot slots are disjoint ranges and only robot slots ever
                # have their identity touched, so a ball slot's identity is uniform by
                # construction and rewriting it is a no-op.
                uni = np.full(
                    (self.w, self.r, n_take, self._c.n_identities),
                    1.0 / self._c.n_identities,
                    FLOAT,
                )
                cur = np.take_along_axis(self.identity, si[..., None], axis=2)
                np.put_along_axis(
                    self.identity, si[..., None], np.where(take[..., None], uni, cur), axis=2
                )

    # -- identity -------------------------------------------------------------------------

    def _decay_identity(self, dt) -> None:
        """Robot slots only: a ball slot is never `ROBOT` kind, so the mask below is false
        across the whole 220-slot ball pool and the blend there is a no-op."""
        c = self._c
        if c.identity_forget_tau <= 0:
            return
        lo = self.n_ball
        a = np.exp(-dt / c.identity_forget_tau)[..., None, None]
        m = (self.alive[..., lo:] & (self.kind[..., lo:] == TargetKind.ROBOT))[..., None]
        idn = self.identity[..., lo:, :]
        blended = a * idn + (1.0 - a) / c.n_identities
        self.identity[..., lo:, :] = np.where(m, blended, idn)

    def _smear_confusable_identities(self, dt) -> None:
        """Blend identity between robot tracks close enough to have swapped. Occlusion does
        not destroy identity; ambiguous association does."""
        c = self._c
        lo = self.n_ball
        idn = self.identity[..., lo:, :]
        live = (self.alive[..., lo:] & (self.kind[..., lo:] == TargetKind.ROBOT))[..., None]
        px = self.x[0, ..., lo:]
        py = self.x[1, ..., lo:]
        d = np.sqrt(
            (px[..., :, None] - px[..., None, :]) ** 2
            + (py[..., :, None] - py[..., None, :]) ** 2
        )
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

    def _apply_negative_information(self, p_detect, hit, fc, m, alive_c) -> None:
        """A track we SHOULD have seen and did not is evidence of absence, weighted by how
        likely seeing it was. All three arrays are in candidate space."""
        pe = self._gather(self.p_exist, fc, m)
        miss = alive_c & ~hit & (p_detect > 0.0)
        self._scatter(
            self.p_exist,
            fc,
            np.where(miss, np.maximum(pe * (1.0 - p_detect), self._c.p_exist_floor), pe),
        )

    def suppress_region(self, center: np.ndarray, radius: float, kind: int) -> None:
        """Crush existence where the ego knows the floor is empty — its own intake mouth."""
        c = np.asarray(center)
        dx = self.x[0] - c[..., 0, None]
        dy = self.x[1] - c[..., 1, None]
        hit = self.alive & (self.kind == kind) & (dx * dx + dy * dy < radius**2)
        self.p_exist = np.where(hit, self._c.p_exist_floor, self.p_exist)

    def _confidence(self, sl: slice = slice(None), P: np.ndarray | None = None) -> np.ndarray:
        Pm = self.P if P is None else P
        var = 0.5 * (Pm[0, 0][..., sl] + Pm[1, 1][..., sl])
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

    def _gain_decay(self, dt, kind, alive):
        c = self._c
        is_robot = kind == TargetKind.ROBOT
        tau = np.where(is_robot, c.robot_vel_tau, c.ball_vel_tau)
        move = alive & (dt > 0.0)
        d = np.where(move, np.exp(-dt / tau), 1.0)
        g = np.where(tau > 1e5, dt, tau * (1.0 - d))
        return np.where(move, g, 0.0), d, move, is_robot

    def snapshot(self, t_now: float) -> BatchedBelief:
        """Belief extrapolated to now on a throwaway copy, so the reported covariance
        carries the cost of covering the perception latency.

        Only the position block of the extrapolated covariance is ever read, so this walks
        eight planes of P and writes two, rather than the full sixteen `_predict` needs to
        keep filtering. At 228 slots that is where the readout's cost lives.
        """
        c = self._c
        dt = np.maximum(0.0, t_now - self.t_belief)[..., None]
        g, d, move, is_robot = self._gain_decay(dt, self.kind, self.alive)
        P = self.P
        q_pp = np.where(move, np.where(is_robot, c.robot_accel_sigma**2 * dt**4 / 4.0,
                                       (c.ball_pos_rw**2) * dt), 0.0)
        v00 = P[0, 0] + g * P[2, 0] + g * (P[0, 2] + g * P[2, 2]) + q_pp
        v11 = P[1, 1] + g * P[3, 1] + g * (P[1, 3] + g * P[3, 3]) + q_pp
        loc = 1.0 / (1.0 + 0.5 * (v00 + v11) / (c.conf_ref_sigma**2))
        return BatchedBelief(
            t=t_now,
            pos=np.stack([self.x[0] + g * self.x[2], self.x[1] + g * self.x[3]], -1),
            vel=np.stack([d * self.x[2], d * self.x[3]], -1),
            conf=np.where(self.alive, self.p_exist * loc, 0.0),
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
        tr_now = self.sensor.current_truth(robot_pose, robot_z)
        for cam, frame in enumerate(frames):
            if not frame.frame_valid.any():
                continue
            self._drop_off_field(frame)
            cam_pose = self.sensor.camera_pose(cam, tr_now)
            cam_xy = np.stack(cam_pose[:2], -1)
            # Negative information is asked for on the SAME near-camera subset association
            # runs on: a track outside the camera's range has p_detect 0 anyway, so
            # evaluating the frustum for all 228 slots is work with a known answer.
            trk = self.tracker
            cand = trk.candidate_slots(cam_xy)
            m = cand.shape[-1]
            fc = trk._fidx(cand)  # noqa: SLF001
            tx = trk._gather(trk.x[0], fc, m)  # noqa: SLF001
            ty = trk._gather(trk.x[1], fc, m)  # noqa: SLF001
            kind = trk._gather(trk.kind, fc, m)  # noqa: SLF001
            p_det = self.sensor.p_detect_at(cam, cam_pose, tx, ty, tr_now)
            p_det = np.where(
                frame.frame_valid[..., None] & (kind == TargetKind.BALL), p_det, 0.0
            )
            self.tracker.update(frame, cam_xy, p_det, cand)
        self.tracker.prune()  # quiet ticks still age tracks out
        return self.tracker.snapshot(t)
