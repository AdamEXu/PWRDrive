"""Sparse metric-depth anchors for scale-aligning the relative depth network.

Two sources of (pixel, metric-z-depth) anchors, both honoring the depth package's
z-depth-meters + [u=col, v=row] pixel convention:

* ``anchors_from_truth`` — idealized anchors sampled straight from a ground-truth depth
  map (the upper bound: perfect sparse depth, no detector in the loop). Used to study how
  align.py behaves when the anchors are noise-free.
* ``anchors_from_apriltags`` — realistic anchors from AprilTag corner geometry: detect
  tag36h11 markers, estimate each tag's 6-DoF pose from its ``tag_size`` and the pinhole
  intrinsics, and read off the camera-frame z-depth of each of the 4 tag corners. Four
  metric anchors per visible tag, from the same detector the real robot uses.

Tag size (``DEFAULT_TAG_SIZE_M``)
--------------------------------
The rendered FRC "36h11-6.5in" tag is a 10x10-module bitmap on a 26.67 cm white panel,
but the detector's ``tag_size`` — the edge whose corners ``det.corners`` land on — is the
BLACK-FRAME outer square: 8 modules = 6.5 in = 0.1651 m. That is exactly
``assets.scene.TAG_BLACK_M`` (see its sizing block: "6.5 in black-frame outer edge ==
detector config tag_size"), which we re-export as the default.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pwrdrive.assets.scene import TAG_BLACK_M
from pwrdrive.perception.calibration import CAMERA_CALIB

# Detector tag_size = the black-frame outer edge (6.5 in), NOT the 26.67 cm panel.
DEFAULT_TAG_SIZE_M = TAG_BLACK_M  # 0.1651 m

# Tag-frame corner coordinates in the SAME order as pyapriltags' ``det.corners`` /
# the C ``estimate_tag_pose`` object points: (-1,1),(1,1),(1,-1),(-1,-1) scaled by
# tag_size/2, in the tag's z=0 plane. Established/verified by reprojection below.
_TAG_CORNER_SIGNS = np.array(
    [[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]], dtype=np.float64
)

_MAX_REPROJ_PX = 2.0  # corner-order sanity gate (see anchors_from_apriltags)


@dataclass
class Anchor:
    """One metric-depth anchor: pixel (u=col, v=row) + z-depth in meters."""

    u: float
    v: float
    depth_m: float
    source: str
    tag_id: int | None = None


def anchors_from_truth(
    depth_gt: np.ndarray,
    n: int,
    *,
    rng: np.random.Generator,
    strategy: str = "uniform",
) -> list[Anchor]:
    """Sample ``n`` idealized anchors from a ground-truth depth map at valid pixels.

    Valid = finite and > 0 (invalid pixels are ``np.inf`` per the depth contract).
    ``'uniform'`` samples valid pixels uniformly in image space; ``'stratified'`` spreads
    the samples across depth by partitioning the valid depths into ``n`` quantile bins and
    drawing one pixel per bin (so near and far are both represented). Returns fewer than
    ``n`` anchors only if there are fewer than ``n`` valid pixels.
    """
    if n <= 0:
        return []
    valid = np.isfinite(depth_gt) & (depth_gt > 0)
    vs, us = np.nonzero(valid)  # rows, cols
    if vs.size == 0:
        return []
    depths = depth_gt[vs, us]

    if strategy == "uniform":
        take = min(n, vs.size)
        idx = rng.choice(vs.size, size=take, replace=False)
    elif strategy == "stratified":
        order = np.argsort(depths, kind="stable")
        # Split the depth-sorted indices into n contiguous quantile bins; one per bin.
        bins = np.array_split(order, min(n, vs.size))
        idx = np.array([b[rng.integers(b.size)] for b in bins if b.size > 0])
    else:
        raise ValueError(f"unknown strategy {strategy!r}; use 'uniform' or 'stratified'")

    return [
        Anchor(u=float(us[i]), v=float(vs[i]), depth_m=float(depths[i]), source="truth")
        for i in idx
    ]


def _make_detector():
    from pyapriltags import Detector

    return Detector(families="tag36h11")


def anchors_from_apriltags(
    rgb: np.ndarray,
    cam: str,
    *,
    tag_size_m: float = DEFAULT_TAG_SIZE_M,
    detector=None,
) -> list[Anchor]:
    """Detect tag36h11 markers and return 4 corner anchors per tag (pixel + z-depth).

    Frames are PINHOLE (undistorted), so tag-pose estimation uses ``CAMERA_CALIB[cam].K``
    directly with zero distortion. For each detection we transform the 4 tag-frame corners
    (``±tag_size/2`` in the tag's z=0 plane, in ``det.corners`` order) through the
    recovered pose into the camera frame; the corner's z component is its z-depth. The
    corner PIXELS come from ``det.corners`` itself, keeping pixel<->depth correspondence
    exact. We reproject the transformed corners with K and assert the max error stays
    under ``_MAX_REPROJ_PX`` px — this is the guard that our tag-frame corner order matches
    the detector's, and it fails loudly if the convention ever drifts.
    """
    import cv2

    if cam not in CAMERA_CALIB:
        raise ValueError(f"unknown camera {cam!r}; known: {sorted(CAMERA_CALIB)}")
    K = CAMERA_CALIB[cam].K
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    det = detector if detector is not None else _make_detector()
    detections = det.detect(
        gray,
        estimate_tag_pose=True,
        camera_params=(fx, fy, cx, cy),
        tag_size=tag_size_m,
    )

    half = tag_size_m / 2.0
    # Tag-frame corners (3, 4): [x, y, 0] columns in det.corners order.
    corners_tag = np.vstack(
        [
            _TAG_CORNER_SIGNS[:, 0] * half,
            _TAG_CORNER_SIGNS[:, 1] * half,
            np.zeros(4),
        ]
    )  # (3, 4)

    anchors: list[Anchor] = []
    for d in detections:
        if d.pose_R is None or d.pose_t is None:
            continue
        R = np.asarray(d.pose_R, dtype=np.float64).reshape(3, 3)
        t = np.asarray(d.pose_t, dtype=np.float64).reshape(3, 1)
        cam_pts = R @ corners_tag + t  # (3, 4) camera-frame corner points
        z = cam_pts[2, :]  # z-depth per corner

        # Corner-order verification: project with K, compare to det.corners.
        proj = (K @ cam_pts)[:2] / cam_pts[2]  # (2, 4) pixel coords
        det_uv = np.asarray(d.corners, dtype=np.float64).T  # (2, 4)
        err = np.max(np.linalg.norm(proj - det_uv, axis=0))
        assert err < _MAX_REPROJ_PX, (
            f"tag {d.tag_id}: corner reprojection {err:.2f}px exceeds "
            f"{_MAX_REPROJ_PX}px — corner order mismatch"
        )

        for i in range(4):
            anchors.append(
                Anchor(
                    u=float(d.corners[i, 0]),
                    v=float(d.corners[i, 1]),
                    depth_m=float(z[i]),
                    source="apriltag",
                    tag_id=int(d.tag_id),
                )
            )
    return anchors


def anchors_to_arrays(anchors: list[Anchor]) -> tuple[np.ndarray, np.ndarray]:
    """Pack anchors into ``(uv (N, 2) float32 [u, v], depth (N,) float32)`` for align.py."""
    if not anchors:
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    uv = np.array([[a.u, a.v] for a in anchors], dtype=np.float32)
    depth = np.array([a.depth_m for a in anchors], dtype=np.float32)
    return uv, depth
