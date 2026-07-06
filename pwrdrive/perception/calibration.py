"""Real camera calibration data for the four active A-bot OV2311 cameras (DATA ONLY).

Source of truth: ``docs/ground_truth/robot_code.md`` §3 ("Active A-bot Camera
Intrinsics / Capture Config"), which reads the values VERBATIM from the team's config
(``src/config/cameras/a-bot/<camera>.ts``). Every number below is cited to that file.
These are the exact matrices the team's ``april-server`` / pos-extrapolator use to
UNDISTORT incoming frames, so the sim MUST emit frames distorted by this same model for
the round-trip to recover the pinhole image (perception_plan.md §2).

Distortion model: OpenCV 5-parameter Brown-Conrady ``[k1, k2, p1, p2, k3]`` — the same
ordering ``cv2.undistort`` / ``cv2.initUndistortRectifyMap`` expect. The camera matrix
K is ``[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`` at the native 800x600 resolution.

This module holds ONLY data + trivial accessors — no OpenCV, no rendering — so the infra
feeder (which may import it in-process) stays dependency-light.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Native capture resolution for all four cameras (robot_code.md §3: 800x600).
CALIB_RES = (800, 600)  # (width, height) px


@dataclass(frozen=True)
class CameraCalibration:
    """One camera's pinhole intrinsics + Brown-Conrady distortion (robot_code.md §3).

    ``K`` is 3x3 float64; ``dist`` is the 5-vector ``[k1, k2, p1, p2, k3]`` float64.
    ``width``/``height`` are the resolution the K is expressed at (800x600).
    """

    name: str
    K: np.ndarray  # (3, 3) float64 camera matrix
    dist: np.ndarray  # (5,) float64 [k1, k2, p1, p2, k3]
    width: int = CALIB_RES[0]
    height: int = CALIB_RES[1]

    def __post_init__(self) -> None:
        # Freeze-friendly validation; the arrays are the calibration contract.
        if self.K.shape != (3, 3):
            raise ValueError(f"{self.name}: K must be 3x3, got {self.K.shape}")
        if self.dist.shape != (5,):
            raise ValueError(f"{self.name}: dist must be length-5, got {self.dist.shape}")


def _calib(name: str, K_rows, dist) -> CameraCalibration:
    return CameraCalibration(
        name=name,
        K=np.array(K_rows, dtype=np.float64),
        dist=np.array(dist, dtype=np.float64),
    )


# --- Verbatim from robot_code.md §3 (cited per camera) --------------------------------
# front_left  : src/config/cameras/a-bot/front_left.ts:18-25
# front_right : src/config/cameras/a-bot/front_right.ts:18-25
# rear_left   : src/config/cameras/a-bot/rear_left.ts:18-25
# rear_right  : src/config/cameras/a-bot/rear_right.ts:18-25
CAMERA_CALIB: dict[str, CameraCalibration] = {
    "front_left": _calib(
        "front_left",
        [[455.332, 0.0, 395.913], [0.0, 455.171, 334.9959], [0.0, 0.0, 1.0]],
        [0.0529963, -0.0945668, 0.000320554, 0.0000654123, 0.030807495],
    ),
    "front_right": _calib(
        "front_right",
        [[454.851, 0.0, 407.49], [0.0, 454.6447, 336.0282], [0.0, 0.0, 1.0]],
        [0.05002380001817732, -0.079, -0.0003529, -0.000122, 0.01493],
    ),
    "rear_left": _calib(
        "rear_left",
        [[457.1759, 0.0, 403.1777], [0.0, 457.1069, 340.0624], [0.0, 0.0, 1.0]],
        [0.0533, -0.09247, -0.0002978, -0.000189, 0.0283],
    ),
    "rear_right": _calib(
        "rear_right",
        [[456.549, 0.0, 404.488], [0.0, 456.5886, 320.76], [0.0, 0.0, 1.0]],
        [0.050907, -0.0819, -0.000034809075335798206, 0.0002923, 0.0186098],
    ),
}
