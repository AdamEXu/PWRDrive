"""Synthetic camera detections: ground-truth sim state -> DetectionBatch.

The only file with a sim-to-real gap; everything downstream is shared with the robot.

Four effects carry the realism, in order of how badly getting them wrong misleads a
policy: cadence (most ticks are pure extrapolation), anisotropic noise (range error >>
bearing error), common-mode ego pose error (shifts a whole frame together, so the policy
cannot average it away), and vertical FOV (a level camera cannot see fuel at its own
intake mouth).

Determinism: all draws go through the injected Generator in fixed order (DESIGN §3.1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pwrdrive.belief.config import SensorConfig
from pwrdrive.belief.types import DetectionBatch, FrustumReport, TargetKind

_BALL_RADIUS = 0.075  # m (0.15 m fuel diameter)


@dataclass(frozen=True)
class _Mount:
    """Camera mount in the robot frame. ``pitch`` is radians, positive = nose-down.

    At pitch 0 a camera 0.40 m above a ball cannot see the floor closer than 0.61 m; 20-25
    deg down pulls that to 0.30-0.25 m and still keeps the horizon. Past ~34 deg the
    horizon leaves the frame. All four A-bot plates are vertical, so the hole is real.
    """

    x: float
    y: float
    z: float
    yaw: float
    hfov: float
    vfov: float
    pitch: float = 0.0


def make_mount(
    x: float,
    y: float,
    z: float,
    yaw_deg: float,
    pitch_deg: float = 0.0,
    hfov_deg: float = 82.6,
    vfov_deg: float = 66.8,
) -> _Mount:
    """Hypothetical mount, for A/B-ing layouts before drilling anything. FOV defaults are
    the OV2311's measured values (robot_code.md §3)."""
    return _Mount(
        x=x,
        y=y,
        z=z,
        yaw=math.radians(yaw_deg),
        pitch=math.radians(pitch_deg),
        hfov=math.radians(hfov_deg),
        vfov=math.radians(vfov_deg),
    )


# Proposed build: the FOUR EXISTING plate positions re-aimed, plus ONE new plate at the
# rear-left, all fitted with Arducam B0610 (AR0234 wide, 98 deg H, MJPEG, ~$140).
#
# Height is the binding constraint, not azimuth. The intake flips UP to the turret when
# stowed, so it occupies the space above ~0.5 m across the whole front; the existing
# cameras work precisely because they sit UNDER it. Nothing here exceeds 0.49 m. An earlier
# revision put a camera at 0.70 m and would have stared into the stowed intake full time.
#
# Aims are constrained to +-60 deg of each plate's outward normal: a plate camera turned
# further inward looks across the robot through its own chassis.
PROPOSED_MOUNTS = (
    # name, x, y, z(sim = height above carpet + 0.15), yaw_deg, pitch_deg
    ("front_left", 0.0813, 0.324, 0.64, 15.9, 15.0),
    ("front_right", 0.136, -0.324, 0.48, -29.7, 15.0),
    ("rear_left", -0.0813, 0.324, 0.625, 114.6, 10.0),
    ("rear_right", -0.297, -0.297, 0.403, -88.5, 10.0),
    ("rear_left_out", -0.340, 0.260, 0.53, 202.6, 10.0),
)

# Arducam B0610 (AR0234 wide). Vendor H/V figures, not a pinhole derivation from the
# diagonal -- that overestimated the narrower sibling by ~4 deg.
B0610_HFOV_DEG = 98.0
B0610_VFOV_DEG = 70.0


# The best a FOUR-camera ring can do if no plate were drilled yet: positions, heights,
# pitch and all four yaws searched jointly on the same B0610 lens as PROPOSED_MOUNTS
# (belief_diag/optimize_4cam.py). It is worth carrying as a reference point, not as a
# build: 4 x 98 deg = 392 deg of raw budget, but mount parallax spends the surplus, so the
# ring still does not close. The optimiser buys the front and the rear and pays for them
# with both flanks — 50 deg blind to the right, 30 deg to the left, at every range.
#
# Asymmetry is not a search artefact. The intake mouth blocks the middle of the front
# bumper, so the two forward cameras must sit on the side faces and squint inward; once
# they do, the cheapest place left for the rear pair is one rear-face plate and one more
# side plate, and there is no reason for that pair to land symmetrically.
OPTIMAL4_MOUNTS = (
    # name, x, y, z(sim), yaw_deg, pitch_deg -- 0.360 m above carpet, 20 deg down
    ("front_left_pillar", 0.1524, 0.4572, 0.510, 11.6, 20.0),
    ("front_right_pillar", 0.1524, -0.4572, 0.510, -11.6, 20.0),
    ("rear_left", -0.4572, 0.0762, 0.510, 110.5, 20.0),
    ("rear_right_pillar", -0.1524, -0.4572, 0.510, -168.4, 20.0),
)


def optimal4_mounts(hfov_deg: float = B0610_HFOV_DEG,
                    vfov_deg: float = B0610_VFOV_DEG) -> list[_Mount]:
    """Best-case 4-camera ring, plates free to move. 81.6% azimuth coverage at 1.5 m,
    75.7% at 0.75 m — against 98.3% / 93.5% for the five-camera proposal on the same lens.
    """
    return [
        make_mount(x, y, z, yaw, pitch_deg=pitch, hfov_deg=hfov_deg, vfov_deg=vfov_deg)
        for _, x, y, z, yaw, pitch in OPTIMAL4_MOUNTS
    ]


def proposed_mounts(n_cams: int = 5, hfov_deg: float = B0610_HFOV_DEG,
                    vfov_deg: float = B0610_VFOV_DEG) -> list[_Mount]:
    """Four existing plates re-aimed + one new rear-left plate. 99% azimuth coverage at
    4 m, 96.9% at 1 m, worst gap 6 deg. Re-measure with belief_diag/azimuth_coverage.py.
    """
    return [
        make_mount(x, y, z, yaw, pitch_deg=pitch, hfov_deg=hfov_deg, vfov_deg=vfov_deg)
        for _, x, y, z, yaw, pitch in PROPOSED_MOUNTS[:n_cams]
    ]


def default_mounts(pitch_deg: float | dict[str, float] = 0.0) -> list[_Mount]:
    """The four A-bot mounts (robot_code.md §3 + CAD heights). ``pitch_deg`` overrides
    plate pitch, uniformly or per-camera. Lazy import: render.cameras pulls in mujoco."""
    from pwrdrive.render.cameras import CAMERA_ORDER, CAMERA_RES, reconciled_mounts

    mounts = reconciled_mounts()
    width = CAMERA_RES[0]
    out: list[_Mount] = []
    for name in CAMERA_ORDER:
        m = mounts[name]
        vfov = math.radians(m.fovy_deg)
        # HFOV from the same pinhole model: fy and fovy give fy, then fx ~= fy for these
        # cameras (within 0.5%), so hfov = 2*atan((w/2)/fy).
        fy = (CAMERA_RES[1] / 2.0) / math.tan(vfov / 2.0)
        hfov = 2.0 * math.atan((width / 2.0) / fy)
        p = pitch_deg.get(name, 0.0) if isinstance(pitch_deg, dict) else pitch_deg
        out.append(
            _Mount(
                x=m.x,
                y=m.y,
                z=m.z,
                yaw=m.yaw,
                hfov=hfov,
                vfov=vfov,
                pitch=math.radians(p) if p else m.pitch,
            )
        )
    return out


class CameraSensorModel:
    """Per-ego synthetic detector. ``observe`` returns (None, None) on unserviced ticks.
    Batches are generated from a history ring at the exposure time, so lag is real rather
    than a backdated label on a current measurement."""

    def __init__(
        self,
        ego: int,
        config: SensorConfig | None = None,
        mounts: list[_Mount] | None = None,
        history_ticks: int = 24,
        body_half_height: float = 0.25,
    ) -> None:
        self._c = config or SensorConfig()
        self._ego = ego
        self._mounts = mounts if mounts is not None else default_mounts()
        self._n_cams = len(self._mounts)
        # Mount z is CARPET-relative (core.model emits the camera root at `0 0 -box_hz`),
        # so camera height is (robot_z - box_hz) + mount.z.
        self._body_hz = body_half_height

        # Every camera runs its own pipeline on its own schedule. The old model serviced
        # ONE camera per tick round-robin, which silently capped the WHOLE array at the
        # tick rate (50 fps total, 10 Hz each with 5 cameras) no matter how much compute
        # was thrown at it — an artifact of the single shared depth estimator that this
        # stack no longer uses. Phases are staggered so the array doesn't fire in lockstep.
        self._service_dt = 1.0 / max(1e-6, self._c.per_camera_hz)
        self._next_service_t = np.zeros(self._n_cams)
        self._tick_dt: float | None = None  # learned on first observe(); see effective_hz

        self._hist_n = max(2, history_ticks)
        self._hist: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []

        # OU so the error DRIFTS: a policy can partly compensate a slow bias but not white
        # noise, so modelling it as noise changes behaviour.
        self._ego_err = np.zeros(3)  # dx, dy, dyaw
        self._other_cache: dict[int, np.ndarray] = {}

    def _other_idx(self, n_robots: int) -> np.ndarray:
        idx = self._other_cache.get(n_robots)
        if idx is None:
            idx = np.array([i for i in range(n_robots) if i != self._ego], dtype=np.int64)
            self._other_cache[n_robots] = idx
        return idx

    def reset(self, t: float = 0.0) -> None:
        n = self._n_cams
        self._next_service_t = t + self._service_dt * (np.arange(n) / max(1, n))
        self._hist.clear()
        self._ego_err[:] = 0.0

    def effective_per_camera_hz(self, tick_dt: float | None = None) -> float:
        """The rate actually delivered, which may be below the configured one.

        Each camera has its own consumer, so the only ceiling left is the tick rate: a
        camera cannot deliver two frames in one 20 ms tick. Adding cameras no longer
        divides the budget — it costs compute, which is what a Jetson per pair buys.
        """
        dt = tick_dt if tick_dt is not None else (self._tick_dt or 0.02)
        return min(self._c.per_camera_hz, 1.0 / dt)

    # -- main entry point -------------------------------------------------------------------

    def observe(
        self,
        t: float,
        dt: float,
        robot_pose: np.ndarray,  # (N, 3) TRUE x, y, yaw
        robot_z: np.ndarray,  # (N,)
        fuel_pos: np.ndarray,  # (P, 3) TRUE
        fuel_visible: np.ndarray,  # (P,) bool — IN_PLAY only (parked balls are not on the floor)
        rng: np.random.Generator,
    ) -> list[tuple[DetectionBatch, FrustumReport]]:
        """Every camera due this tick, in service order. Empty list on a quiet tick."""
        self._tick_dt = dt
        self._advance_ego_error(dt, rng)
        self._push_history(t, robot_pose, robot_z, fuel_pos, fuel_visible)

        due = np.flatnonzero(self._next_service_t <= t)
        if due.size == 0:
            return []
        # Accumulate, don't restart from t: dropping the sub-tick remainder rounds the
        # period up to whole ticks and silently undershoots (6 Hz became 4.2 Hz). A camera
        # still cannot deliver twice in one tick, so resync anything that fell behind.
        self._next_service_t[due] += self._service_dt
        behind = due[self._next_service_t[due] <= t]
        self._next_service_t[behind] = t + self._service_dt

        t_capture = t - self._c.latency_s
        frame = self._history_at(t_capture)
        if frame is None:
            return []
        _, pose_h, z_h, fuel_h, vis_h = frame
        out = []
        for cam_idx in due:
            batch, frustum = self._render_frame(
                t_capture, int(cam_idx), pose_h, z_h, fuel_h, vis_h, rng
            )
            if batch is not None and frustum is not None:
                out.append((batch, frustum))
        return out

    # -- ego pose error ----------------------------------------------------------------------

    def _advance_ego_error(self, dt: float, rng: np.random.Generator) -> None:
        """Exact OU discretisation, so tick rate doesn't change the stationary sigma."""
        c = self._c
        if c.ego_drift_tau <= 0:
            return
        a = math.exp(-dt / c.ego_drift_tau)
        b = math.sqrt(max(0.0, 1.0 - a * a))
        sig = np.array([c.ego_pos_sigma, c.ego_pos_sigma, c.ego_yaw_sigma])
        self._ego_err = a * self._ego_err + b * sig * rng.standard_normal(3)

    # -- history ring -------------------------------------------------------------------------

    def _push_history(
        self,
        t: float,
        robot_pose: np.ndarray,
        robot_z: np.ndarray,
        fuel_pos: np.ndarray,
        fuel_visible: np.ndarray,
    ) -> None:
        self._hist.append(
            (t, robot_pose.copy(), robot_z.copy(), fuel_pos.copy(), fuel_visible.copy())
        )
        if len(self._hist) > self._hist_n:
            self._hist.pop(0)

    def _history_at(self, t_target: float):
        """Nearest history frame at or before ``t_target``; None early in an episode."""
        if not self._hist:
            return None
        best = None
        for entry in self._hist:
            if entry[0] <= t_target:
                best = entry
            else:
                break
        if best is None:
            return None
        t_h, pose, z, fuel, vis = best
        return t_h, pose, z, fuel, vis

    # -- frame rendering --------------------------------------------------------------------

    def _camera_pose(
        self, mount: _Mount, ego_pose: np.ndarray, ego_z: float, err: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """err=0 gives the TRUE pose (what the camera sees); the OU error gives the
        ESTIMATED pose (what we back-project through). Visibility is exact; coordinates
        are not."""
        x = ego_pose[0] + err[0]
        y = ego_pose[1] + err[1]
        yaw = ego_pose[2] + err[2]
        c, s = math.cos(yaw), math.sin(yaw)
        cam = np.array(
            [
                x + c * mount.x - s * mount.y,
                y + s * mount.x + c * mount.y,
                (ego_z - self._body_hz) + mount.z,
            ]
        )
        return cam, yaw + mount.yaw

    def _render_frame(
        self,
        t_capture: float,
        cam_idx: int,
        robot_pose: np.ndarray,
        robot_z: np.ndarray,
        fuel_pos: np.ndarray,
        fuel_visible: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[DetectionBatch | None, FrustumReport | None]:
        c = self._c
        mount = self._mounts[cam_idx]
        ego = self._ego
        cam_true, yaw_true = self._camera_pose(
            mount, robot_pose[ego], float(robot_z[ego]), np.zeros(3)
        )
        cam_est, yaw_est = self._camera_pose(
            mount, robot_pose[ego], float(robot_z[ego]), self._ego_err
        )

        # Occluders: every OTHER robot, as a bumper-radius circle. Same array as the robot
        # target set, so index once.
        other = self._other_idx(robot_pose.shape[0])
        rob_xy = robot_pose[other][:, :2]
        occ_xy = rob_xy
        rob_z = robot_z[other]

        # --- candidate targets ---------------------------------------------------------
        ball_vis = fuel_pos[fuel_visible]
        ball_xy = ball_vis[:, :2]
        ball_z = ball_vis[:, 2]

        b_fov, b_rob_blocked, b_rng, b_bear = self._frustum(
            cam_true, yaw_true, mount, ball_xy, ball_z, occ_xy, _BALL_RADIUS
        )
        r_fov, r_rob_blocked, r_rng, r_bear = self._frustum(
            cam_true, yaw_true, mount, rob_xy, rob_z + 0.25, occ_xy, 0.45
        )

        # Fraction is over targets IN THE FRUSTUM, not the whole 504-ball pool — computing
        # it against the pool read ~0.95 every frame and silently dropped every frame.
        in_fov = int(b_fov.sum())
        if in_fov > 6:
            blocked_frac = float(b_rob_blocked[b_fov].mean())
            if blocked_frac > c.global_corruption_occ_frac:
                return None, None

        b_vis = b_fov & ~b_rob_blocked
        r_vis = r_fov & ~r_rob_blocked
        # Ball-on-ball self-occlusion (fuel sits in dense piles; the back of a pile is not
        # visible and pretending otherwise would hand the policy an x-ray of every depot).
        b_vis = self._cull_ball_pile(b_vis, b_rng, b_bear)

        # Report §1 caveat 1: the residual gate over-rejects ~half of ACCURATE frames at
        # its current tuning, so whole frames vanish for no perceptual reason.
        if rng.random() > c.frame_gate_pass_rate:
            return None, None

        pos_list: list[np.ndarray] = []
        cov_list: list[np.ndarray] = []
        kind_list: list[int] = []

        for vis, rngs, bears, kind, p_plateau in (
            (b_vis, b_rng, b_bear, TargetKind.BALL, c.p_detect_ball),
            (r_vis, r_rng, r_bear, TargetKind.ROBOT, c.p_detect_robot),
        ):
            idx = np.flatnonzero(vis)
            if idx.size == 0:
                continue
            rr = rngs[idx]
            bb = bears[idx]
            p_det = p_plateau * self._range_falloff(rr)
            keep = rng.random(idx.size) < p_det
            rr, bb = rr[keep], bb[keep]
            if rr.size == 0:
                continue
            pos, cov = self._measure(rr, bb, cam_est, yaw_est, rng)
            pos_list.append(pos)
            cov_list.append(cov)
            kind_list.extend([int(kind)] * rr.size)

        # A policy that has never seen a false positive will chase them on the field.
        n_fp = int(rng.poisson(c.false_positive_per_frame))
        if n_fp:
            fp_rng = rng.uniform(0.8, c.max_range, size=n_fp)
            fp_bear = rng.uniform(-mount.hfov / 2.0, mount.hfov / 2.0, size=n_fp)
            pos, cov = self._measure(fp_rng, fp_bear, cam_est, yaw_est, rng)
            pos_list.append(pos)
            cov_list.append(cov)
            kind_list.extend([int(TargetKind.BALL)] * n_fp)

        if pos_list:
            batch = DetectionBatch(
                t_capture=t_capture,
                camera=cam_idx,
                pos=np.concatenate(pos_list, axis=0),
                cov=np.concatenate(cov_list, axis=0),
                kind=np.asarray(kind_list, dtype=np.int8),
            )
        else:
            batch = DetectionBatch.empty(t_capture, cam_idx)

        frustum = FrustumReport(
            t_capture=t_capture,
            camera=cam_idx,
            p_detect_fn=self._make_p_detect_fn(cam_true, yaw_true, mount, occ_xy),
        )
        return batch, frustum

    # -- geometry -----------------------------------------------------------------------------

    def _frustum(
        self,
        cam: np.ndarray,
        cam_yaw: float,
        mount: _Mount,
        xy: np.ndarray,
        z: np.ndarray,
        occ_xy: np.ndarray,
        occ_skip_radius: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(in_fov, blocked_by_robot, range, bearing). Kept separate so callers can ask
        what fraction of the visible set is blocked."""
        n = xy.shape[0]
        if n == 0:
            z0 = np.zeros(0, dtype=bool)
            return z0, z0, np.zeros(0), np.zeros(0)
        d = xy - cam[:2]
        cy, sy = math.cos(cam_yaw), math.sin(cam_yaw)
        fwd = d[:, 0] * cy + d[:, 1] * sy
        lat = -d[:, 0] * sy + d[:, 1] * cy
        rng_h = np.sqrt(fwd * fwd + lat * lat)
        bearing = np.zeros(n)
        in_fov = np.zeros(n, dtype=bool)

        # Range/hemisphere prefilter before any trig. A 6 m camera on a 16 m field keeps
        # under 10% of the pool, and arctan2 over all 504 was the frame's hottest call.
        # Bearing is left at 0 for the rejects; nothing downstream reads it unless in_fov.
        cand = np.flatnonzero((fwd > 0.0) & (rng_h < self._c.max_range))
        if cand.size:
            b = np.arctan2(lat[cand], fwd[cand])
            bearing[cand] = b
            # Elevation is tested against the camera's OPTICAL AXIS, which sits at -pitch
            # (positive pitch = nose-down), not against the horizon. This is what makes
            # tilting a camera down actually buy near-field coverage in the model.
            elev = np.arctan2(z[cand] - cam[2], np.maximum(rng_h[cand], 1e-6))
            in_fov[cand] = (np.abs(b) < mount.hfov / 2.0) & (
                np.abs(elev + mount.pitch) < mount.vfov / 2.0
            )
        blocked = np.zeros(n, dtype=bool)
        if occ_xy.shape[0]:
            # Only the in-frustum subset can be blocked, and it is typically <10% of the
            # 504-ball pool — ray-testing the whole pool then masking cost ~10x.
            seen = np.flatnonzero(in_fov)
            if seen.size:
                blocked[seen] = self._occluded_by_circles(
                    cam[:2], xy[seen], occ_xy, occ_skip_radius
                )
        return in_fov, blocked, rng_h, bearing

    def _occluded_by_circles(
        self, cam_xy: np.ndarray, xy: np.ndarray, occ_xy: np.ndarray, self_radius: float
    ) -> np.ndarray:
        """Blocked by a nearer bumper disc. ``self_radius`` stops self-occlusion."""
        rad2 = self._c.robot_occluder_radius**2
        seg = xy - cam_xy  # (T, 2)
        seg_len2 = np.maximum((seg * seg).sum(axis=1), 1e-9)
        rel = occ_xy - cam_xy  # (O, 2)
        t = (rel @ seg.T).T / seg_len2[:, None]  # (T, O)
        t_cl = np.clip(t, 0.0, 1.0)
        # Squared perpendicular offset from occluder to the camera->target segment; kept
        # squared so this stays free of the (T, O, 2) temporaries a norm would need.
        px = rel[None, :, 0] - t_cl * seg[:, None, 0]
        py = rel[None, :, 1] - t_cl * seg[:, None, 1]
        tx = occ_xy[None, :, 0] - xy[:, None, 0]
        ty = occ_xy[None, :, 1] - xy[:, None, 1]
        # Only count blockers strictly between the camera and the target, and do not let a
        # disc centred ON the target occlude it.
        blocking = (
            (px * px + py * py < rad2)
            & (t > 0.02)
            & (t < 0.98)
            & (tx * tx + ty * ty > self_radius**2)
        )
        return blocking.any(axis=1)

    def _cull_ball_pile(
        self, vis: np.ndarray, rng_h: np.ndarray, bearing: np.ndarray
    ) -> np.ndarray:
        """Angular-extent cull over the in-frustum subset only, so O(n^2) is harmless."""
        idx = np.flatnonzero(vis)
        if idx.size < 2:
            return vis
        r = rng_h[idx]
        b = bearing[idx]
        order = np.argsort(r)
        r, b, idx = r[order], b[order], idx[order]
        ang_rad = np.arcsin(np.clip(_BALL_RADIUS / np.maximum(r, _BALL_RADIUS), -1.0, 1.0))
        # Pair (i, j) with i nearer than j: j is hidden if their bearings overlap.
        db = np.abs(b[None, :] - b[:, None])
        nearer = np.tril(np.ones((idx.size, idx.size), dtype=bool), -1).T  # i < j
        hidden = ((db < ang_rad[:, None]) & nearer).any(axis=0)
        out = vis.copy()
        out[idx[hidden]] = False
        return out

    def _range_falloff(self, r: np.ndarray) -> np.ndarray:
        c = self._c
        span = max(1e-6, c.max_range - c.full_range)
        return np.clip((c.max_range - r) / span, 0.0, 1.0)

    def _measure(
        self,
        r_true: np.ndarray,
        bearing_true: np.ndarray,
        cam_est: np.ndarray,
        cam_yaw_est: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Polar measurement, back-projected through the ESTIMATED pose. The reported
        covariance is the same anisotropic ellipse rotated to field frame, so the Kalman
        gain trusts cross-range and distrusts along-range."""
        c = self._c
        n = r_true.size
        sigma_r = c.depth_absrel * r_true
        catastrophic = rng.random(n) < c.catastrophic_rate
        sigma_r = np.where(catastrophic, sigma_r * c.catastrophic_scale, sigma_r)
        sigma_b = c.pixel_sigma / c.focal_px  # rad, range-independent

        r_meas = r_true + sigma_r * rng.standard_normal(n)
        r_meas = np.maximum(r_meas, 0.05)
        b_meas = bearing_true + sigma_b * rng.standard_normal(n)

        theta = cam_yaw_est + b_meas
        pos = np.stack(
            [cam_est[0] + r_meas * np.cos(theta), cam_est[1] + r_meas * np.sin(theta)], axis=1
        )

        # Plus ego pose uncertainty: real error the tracker can't see, so it belongs in R.
        var_along = sigma_r**2
        var_cross = (r_meas * sigma_b) ** 2
        ct, st = np.cos(theta), np.sin(theta)
        cov = np.empty((n, 2, 2))
        cov[:, 0, 0] = var_along * ct**2 + var_cross * st**2
        cov[:, 1, 1] = var_along * st**2 + var_cross * ct**2
        cov[:, 0, 1] = cov[:, 1, 0] = (var_along - var_cross) * ct * st
        ego_var = c.ego_pos_sigma**2
        cov[:, 0, 0] += ego_var
        cov[:, 1, 1] += ego_var
        return pos, cov

    def _make_p_detect_fn(self, cam: np.ndarray, cam_yaw: float, mount: _Mount, occ_xy: np.ndarray):
        """Negative-information closure. Returns the same range-dependent probability the
        detection roll used, so a miss is weighted by how surprising it was."""

        def fn(xy: np.ndarray) -> np.ndarray:
            xy = np.atleast_2d(np.asarray(xy, dtype=float))
            if xy.shape[0] == 0:
                return np.zeros(0)
            z = np.full(xy.shape[0], _BALL_RADIUS)
            in_fov, blocked, rng_h, _ = self._frustum(
                cam, cam_yaw, mount, xy, z, occ_xy, _BALL_RADIUS
            )
            p = self._c.p_detect_ball * self._range_falloff(rng_h)
            return np.where(in_fov & ~blocked, p, 0.0)

        return fn
