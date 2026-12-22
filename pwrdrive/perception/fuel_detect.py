"""Colour-based fuel detection: camera frame -> field-frame ball positions.

    chroma mask -> run-based components -> bottom-edge ranging -> size gate -> tiling

Exists because near-field knowledge is limited by revisit RATE, not per-detection
accuracy (the win holds even at 20% range error and saturates around 5 Hz/camera).

Range comes off the blob's BOTTOM EDGE, not its centroid: the bottom is where fuel meets
carpet, true for a lone ball and a heaped depot row alike. Centroid ranging sent a depot
row to 63 m. The "yellow on robots too" filter is then a size check, not a colour one —
an elevated marking back-projects too far, so the ball it would have to be is smaller
than the blob is.

Error grows as r^2/(h*f), so past 6 m a pixel is worth metres and the detector reports
NOTHING rather than garbage. Rear cameras (h=0.25) are twice as sensitive as the front.

No OpenCV; ~12 ms per 800x600 frame on one M3 Max core, flat in how much fuel is in view.

HARDWARE: the chroma path needs a colour sensor. The B0322/OV2311 rig is MONOCHROME
(``score_mono_fallback`` exists for it); the AR0234/B0495 modules the team owns are
colour, so on that rig this detector runs for real. Two things change with them and
neither is free — see ``docs/camera_hardware.md``:

  - Colour makes the chroma mask meaningful on hardware, but the thresholds here were
    tuned on RENDERED frames (chroma ~0.78 fuel, ~0.52 tan field structure). A Bayer
    sensor under stage lighting with auto-white-balance will not reproduce those; they
    must be re-tuned against real frames before any real-world claim.
  - 1920x1200 at fx 1187 px is 2.6x the OV2311's angular resolution, so the r^2/(h*f)
    range error at a given range drops by the same factor, and the min_ball_px /
    min_area_px gates are now far too loose — they are pixel counts, not angles.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pwrdrive.perception.calibration import CameraCalibration

BALL_RADIUS = 0.075  # m (0.15 m fuel diameter)


@dataclass(frozen=True)
class FuelDetection:
    """One detected ball, in the field frame."""

    field_xy: np.ndarray  # (2,) field-frame position of the ball centre
    range_m: float  # horizontal range from the camera
    bearing_rad: float  # bearing in the camera frame
    area_px: int
    score: float  # 0..1, how well the two range estimates agreed
    range_plane: float  # ground-plane back-projection estimate
    range_size: float  # apparent-size estimate


@dataclass(frozen=True)
class DetectorConfig:
    # Measured off rendered frames: fuel ~0.78, carpet ~0. The binding constraint is the
    # TAN FIELD STRUCTURE at ~0.52, which swallowed whole frames at a naive 0.22.
    chroma_min: float = 0.65
    value_min: int = 45
    min_area_px: int = 12
    max_area_px: int = 200000
    min_ball_px: float = 1.2
    # Blob half-thickness / the ball radius its own range implies. 1.0 for an isolated
    # ball, several for a legitimate pile, <1 for an elevated marking that ranged too far.
    size_ratio_lo: float = 0.45
    size_ratio_hi: float = 14.0
    max_cells_x: int = 14
    max_cells_y: int = 5
    max_range: float = 6.0
    min_downward_ray: float = 1e-3


def yellowness(rgb: np.ndarray) -> np.ndarray:
    """(R+G)/2 - B over the max channel — a cheap LAB b*. Normalising by intensity is what
    survives shadow: a ball in shade is darker but no less yellow."""
    a = rgb.astype(np.float32)
    mx = a.max(axis=2)
    denom = np.maximum(mx, 1.0)
    return ((a[..., 0] + a[..., 1]) * 0.5 - a[..., 2]) / denom


def _row_runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RLE every row. Returns (row, start, end_inclusive)."""
    h, w = mask.shape
    padded = np.zeros((h, w + 2), dtype=bool)
    padded[:, 1:-1] = mask
    d = np.diff(padded.astype(np.int8), axis=1)
    sr, sc = np.nonzero(d == 1)
    er, ec = np.nonzero(d == -1)
    # Starts and ends pair up in order within each row by construction.
    return sr, sc, ec - 1


def label_blobs(mask: np.ndarray, min_area: int, max_area: int) -> list[tuple]:
    """8-connected labelling over row RUNS, not pixels -> (area, cy, cx, y0, y1, x0, x1).

    The pixel-wise version cost 100-330 ms/frame against a 30 Hz budget; runs make it ~12
    and stop the cost scaling with how much fuel is in view.
    """
    rows, starts, ends = _row_runs(mask)
    n = rows.size
    if n == 0:
        return []

    parent = np.arange(n, dtype=np.int64)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return int(a)

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    # Index of the first run in each row, so adjacent rows can be compared as slices.
    row_start = np.searchsorted(rows, np.arange(mask.shape[0] + 1))
    for y in range(1, mask.shape[0]):
        a0, a1 = row_start[y], row_start[y + 1]
        b0, b1 = row_start[y - 1], row_start[y]
        if a0 == a1 or b0 == b1:
            continue
        # 8-connectivity: runs touch if they overlap when one is widened by a pixel.
        i, j = a0, b0
        while i < a1 and j < b1:
            if ends[j] + 1 < starts[i]:
                j += 1
            elif ends[i] + 1 < starts[j]:
                i += 1
            else:
                union(i, j)
                # Advance whichever run ends first; the other may touch more.
                if ends[i] <= ends[j]:
                    i += 1
                else:
                    j += 1

    roots = np.array([find(i) for i in range(n)], dtype=np.int64)
    lengths = (ends - starts + 1).astype(np.int64)

    uniq, inv = np.unique(roots, return_inverse=True)
    k = uniq.size
    area = np.zeros(k, dtype=np.int64)
    np.add.at(area, inv, lengths)
    sum_y = np.zeros(k, dtype=np.float64)
    np.add.at(sum_y, inv, rows * lengths)
    # Sum of x over a run [s, e] is (s + e) * len / 2.
    sum_x = np.zeros(k, dtype=np.float64)
    np.add.at(sum_x, inv, (starts + ends) * lengths / 2.0)
    y0 = np.full(k, mask.shape[0], dtype=np.int64)
    np.minimum.at(y0, inv, rows)
    y1 = np.zeros(k, dtype=np.int64)
    np.maximum.at(y1, inv, rows)
    x0 = np.full(k, mask.shape[1], dtype=np.int64)
    np.minimum.at(x0, inv, starts)
    x1 = np.zeros(k, dtype=np.int64)
    np.maximum.at(x1, inv, ends)

    keep = (area >= min_area) & (area <= max_area)
    return [
        (
            int(area[i]),
            float(sum_y[i] / area[i]),
            float(sum_x[i] / area[i]),
            int(y0[i]),
            int(y1[i]),
            int(x0[i]),
            int(x1[i]),
        )
        for i in np.flatnonzero(keep)
    ]


def undistort_point(u: float, v: float, calib: CameraCalibration, iters: int = 4) -> tuple:
    """Invert Brown-Conrady for one point. Only blob centroids are undistorted, never the
    whole image. Four iterations converges for these mild coefficients (|k1| ~ 0.05)."""
    K, d = calib.K, calib.dist
    x = (u - K[0, 2]) / K[0, 0]
    y = (v - K[1, 2]) / K[1, 1]
    k1, k2, p1, p2, k3 = d
    x0, y0 = x, y
    for _ in range(iters):
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        x = (x0 - dx) / radial
        y = (y0 - dy) / radial
    return x, y


def detect_fuel(
    rgb: np.ndarray,
    calib: CameraCalibration,
    cam_xyz: np.ndarray,
    cam_yaw: float,
    cam_pitch: float = 0.0,
    config: DetectorConfig | None = None,
) -> list[FuelDetection]:
    """Find fuel in one frame, in field coordinates. Camera pose error lands here as a
    common-mode shift of every detection in the frame."""
    cfg = config or DetectorConfig()
    chroma = yellowness(rgb)
    value = rgb.max(axis=2)
    mask = (chroma > cfg.chroma_min) & (value > cfg.value_min)
    if not mask.any():
        return []

    blobs = label_blobs(mask, cfg.min_area_px, cfg.max_area_px)
    if not blobs:
        return []

    fx, fy = calib.K[0, 0], calib.K[1, 1]
    cp, sp = np.cos(cam_pitch), np.sin(cam_pitch)
    # Ranging is done off the CARPET plane (the ball's contact line), not the ball-centre
    # plane, so the relevant height is the full camera height.
    cam_h = float(cam_xyz[2])

    def ray_to_plane(u: float, v: float, plane_h: float):
        """Ray x horizontal plane ``plane_h`` below the camera; None if level or rising."""
        xn, yn = undistort_point(u, v, calib)
        down = yn * cp + sp  # downward component after nose-down pitch
        fwd = -yn * sp + cp  # forward component
        if fwd <= 0 or down <= cfg.min_downward_ray:
            return None
        t = plane_h / down
        return t * fwd, t * xn

    out: list[FuelDetection] = []
    for area, _by, bx, y0, y1, x0, x1 in blobs:
        bw, bh = x1 - x0 + 1, y1 - y0 + 1

        # Bottom edge, not centroid: a pile's centroid floats up the heap. This is what
        # made a depot row back-project to 63 m.
        hit = ray_to_plane(bx, float(y1), cam_h)
        if hit is None:
            continue
        forward, lateral = hit
        range_plane = float(np.hypot(forward, lateral))
        if range_plane > cfg.max_range or range_plane < 0.05:
            continue

        # Consistency check: an elevated marking ranges too far, so the ball it would
        # have to be is far smaller than the blob really is.
        f_mean = 0.5 * (fx + fy)
        exp_r_px = f_mean * BALL_RADIUS / max(range_plane, 1e-3)
        short_px = 0.5 * min(bw, bh)
        if short_px < cfg.min_ball_px:
            continue
        size_ratio = short_px / max(exp_r_px, 1e-6)
        if not (cfg.size_ratio_lo <= size_ratio <= cfg.size_ratio_hi):
            continue
        # score: 1.0 when the blob is exactly one ball thick, tapering as it thickens.
        score = float(np.clip(1.0 / max(size_ratio, 1.0), 0.0, 1.0))
        range_size = float(f_mean * BALL_RADIUS / max(short_px, 1e-6))

        # Tile: a depot row is one component covering many balls, and "spread along here"
        # is more useful than one centroid in the middle of it.
        cell = max(2.0 * exp_r_px, 3.0)
        nx = int(np.clip(round(bw / cell), 1, cfg.max_cells_x))
        ny = int(np.clip(round(bh / cell), 1, cfg.max_cells_y))
        for iy in range(ny):
            # Each band at its own bottom edge, so a deep pile spreads in range.
            v = y0 + (iy + 1) * bh / ny
            for ix in range(nx):
                u = x0 + (ix + 0.5) * bw / nx
                h2 = ray_to_plane(u, v, cam_h)
                if h2 is None:
                    continue
                fwd2, lat2 = h2
                r2 = float(np.hypot(fwd2, lat2))
                if r2 > cfg.max_range or r2 < 0.05:
                    continue
                bearing = float(np.arctan2(-lat2, fwd2))
                theta = cam_yaw + bearing
                out.append(
                    FuelDetection(
                        field_xy=np.array(
                            [cam_xyz[0] + r2 * np.cos(theta), cam_xyz[1] + r2 * np.sin(theta)]
                        ),
                        range_m=r2,
                        bearing_rad=bearing,
                        area_px=int(area / max(nx * ny, 1)),
                        score=score,
                        range_plane=range_plane,
                        range_size=range_size,
                    )
                )
    return out


def detections_to_batch(
    dets: list[FuelDetection],
    t_capture: float,
    camera: int,
    bearing_sigma_rad: float = 0.004,
    range_rel_sigma: float = 0.06,
    pose_sigma: float = 0.10,
):
    """Pack into a ``belief.DetectionBatch``. Along-ray sigma is ~6% of range here versus
    ~18% for monocular depth, so the ellipse is much rounder than the depth path's."""
    from pwrdrive.belief.types import DetectionBatch, TargetKind

    if not dets:
        return DetectionBatch.empty(t_capture, camera)
    n = len(dets)
    pos = np.stack([d.field_xy for d in dets])
    cov = np.empty((n, 2, 2))
    for i, d in enumerate(dets):
        infl = 1.0 + 2.0 * (1.0 - d.score)
        s_along = (range_rel_sigma * d.range_m * infl) ** 2 + pose_sigma**2
        s_cross = (d.range_m * bearing_sigma_rad) ** 2 + pose_sigma**2
        th = d.bearing_rad
        ct, st = np.cos(th), np.sin(th)
        cov[i, 0, 0] = s_along * ct**2 + s_cross * st**2
        cov[i, 1, 1] = s_along * st**2 + s_cross * ct**2
        cov[i, 0, 1] = cov[i, 1, 0] = (s_along - s_cross) * ct * st
    return DetectionBatch(
        t_capture=t_capture,
        camera=camera,
        pos=pos,
        cov=cov,
        kind=np.full(n, int(TargetKind.BALL), dtype=np.int8),
    )


def score_mono_fallback(rgb: np.ndarray) -> np.ndarray:
    """Luma only — what a mono sensor leaves you. Fuel is ~0.80 against carpet at ~0.35,
    so brightness does separate them, but it also selects white field elements, glare and
    the driver station wall. Provided so the cost of staying mono is measurable."""
    a = rgb.astype(np.float32)
    return (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]) / 255.0
