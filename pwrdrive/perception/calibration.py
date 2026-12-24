"""Camera calibration data for the two camera rigs this robot has worn (DATA ONLY).

Two rigs are described, selected by ``PWRDRIVE_CAMERA_RIG`` (see ``ACTIVE_RIG``):

``ov2311_4cam`` (default)
    Four Arducam B0322 / OV2311, monochrome global shutter, captured at 800x600.
    Source of truth: ``docs/ground_truth/robot_code.md`` §3, which reads the values
    VERBATIM from the team's config (``src/config/cameras/a-bot/<camera>.ts``). These
    are the exact matrices the team's ``april-server`` / pos-extrapolator use to
    UNDISTORT incoming frames, so the sim MUST emit frames distorted by this same model
    for the round-trip to recover the pinhole image (perception_plan.md §2).

``ar0234_5cam``
    Five Arducam B0495 / AR0234, COLOUR global shutter, 1920x1200. The team owns these;
    they are NOT measured. The intrinsics here are DERIVED from the module's optical
    specification, not from a checkerboard — see ``docs/camera_hardware.md`` for the
    derivation, the vendor-FOV disagreement, and what must be measured before these
    numbers are trusted for anything but geometry studies.

Distortion model: OpenCV 5-parameter Brown-Conrady ``[k1, k2, p1, p2, k3]`` — the same
ordering ``cv2.undistort`` / ``cv2.initUndistortRectifyMap`` expect. The camera matrix
K is ``[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`` at the rig's capture resolution.

This module holds ONLY data + trivial accessors — no OpenCV, no rendering — so the infra
feeder (which may import it in-process) stays dependency-light.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

# --- Hardware specs -------------------------------------------------------------------


@dataclass(frozen=True)
class SensorSpec:
    """An image sensor as the vendor datasheet describes it."""

    name: str
    native_res: tuple[int, int]  # (width, height) px of the active array used
    pixel_pitch_um: float
    colour: bool
    global_shutter: bool
    source: str


@dataclass(frozen=True)
class LensSpec:
    """The M12 lens shipped on the module. ``vendor_fov_dhv_deg`` is the marketing
    triple; it is NOT used to build intrinsics — see ``paraxial_focal_px``."""

    name: str
    efl_mm: float
    f_number: float | None
    vendor_fov_dhv_deg: tuple[float | None, float | None, float | None] | None
    source: str


# B0322 datasheet (uctronics B0322_OV2311_Global_Shutter_UVC_Camera_Datasheet.pdf):
# monochrome global-shutter OV2311, 1/2.9", 1600H x 1200V, 3 um pixels, EFL 2.8 mm,
# distortion <1%, no IR filter. The robot captures at 800x600 (2x2 downscale).
OV2311 = SensorSpec("OV2311", (1600, 1200), 3.0, colour=False, global_shutter=True,
                    source="Arducam B0322 datasheet v1.0 (2021-01-06)")
OV2311_LENS = LensSpec("B0322 M12 low-distortion", 2.8, None, (None, 75.0, None),
                       source="Arducam B0322 datasheet, 'FOV: 75deg(H), EFL: 2.8MM, "
                              "Distortion: <1%'")

# Arducam B0495 / B0495C product spec (arducam.com, mirrored by mybotshop.de,
# robotshop, antratek): 1/2.6" AR0234 colour global shutter, 1920x1200 @ 50 fps over
# USB3 (960x600 @ 80 fps binned), 3 um pixels, YUY2, M12 mount, F2.5, EFL 3.56 mm.
AR0234 = SensorSpec("AR0234", (1920, 1200), 3.0, colour=True, global_shutter=True,
                    source="onsemi AR0234CS + Arducam B0495 product spec")
AR0234_LENS = LensSpec("B0495 M12 stock", 3.56, 2.5, (98.0, 85.0, 69.0),
                       source="Arducam B0495 spec table (mirrored mybotshop.de, "
                              "robotshop.com, amazon.com)")

RIG_RES: dict[str, tuple[int, int]] = {
    "ov2311_4cam": (800, 600),
    "ar0234_5cam": (1920, 1200),
    "ar0234_5cam_binned": (960, 600),  # the sensor's real 80 fps mode
}

# Which rig the whole stack models. Default is the legacy OV2311 rig: it is what
# robot_code.md still describes and what every measured number in docs/ was taken
# against. Flipping this to an ar0234 rig changes resolution, intrinsics and camera
# COUNT everywhere downstream — see docs/camera_hardware.md for the blast radius.
ACTIVE_RIG = os.environ.get("PWRDRIVE_CAMERA_RIG", "ov2311_4cam")
if ACTIVE_RIG not in RIG_RES:
    raise ValueError(f"PWRDRIVE_CAMERA_RIG={ACTIVE_RIG!r}; known: {sorted(RIG_RES)}")

CALIB_RES = RIG_RES[ACTIVE_RIG]  # (width, height) px of the ACTIVE rig


@dataclass(frozen=True)
class CameraCalibration:
    """One camera's pinhole intrinsics + Brown-Conrady distortion.

    ``K`` is 3x3 float64; ``dist`` is the 5-vector ``[k1, k2, p1, p2, k3]`` float64.
    ``width``/``height`` are the resolution the K is expressed at.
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


def _calib(name: str, K_rows, dist, res=(800, 600)) -> CameraCalibration:
    return CameraCalibration(
        name=name,
        K=np.array(K_rows, dtype=np.float64),
        dist=np.array(dist, dtype=np.float64),
        width=res[0],
        height=res[1],
    )


# --- Deriving intrinsics from the optical spec ----------------------------------------
# Vendor FOV triples are unreliable: for the OV2311 the datasheet's own 75 deg(H) is
# 6 deg narrower than its own EFL + sensor width imply (81.2 deg), and the team's
# MEASURED front_left K gives 82.6 deg. EFL / pixel pitch, by contrast, predicts the
# measured focal length to 2.5% (2.8 mm / 3 um = 933 px native, 467 px at 800x600, vs
# a measured 455). So focal length is derived from the optics; the vendor angles are
# carried only as a cross-check bracket. See docs/camera_hardware.md.


def paraxial_focal_px(sensor: SensorSpec, lens: LensSpec, res: tuple[int, int]) -> float:
    """Paraxial focal length in pixels at capture resolution ``res``.

    ``efl / pixel_pitch`` is the native-array focal length; binning or downscaling to
    ``res`` scales it by the width ratio.
    """
    f_native = lens.efl_mm * 1000.0 / sensor.pixel_pitch_um
    return f_native * (res[0] / sensor.native_res[0])


def fit_barrel_k1(f_px: float, edge_px: float, half_angle_deg: float) -> float:
    """Radial ``k1`` placing a ray at ``half_angle_deg`` exactly on the image edge.

    Solves ``r_d = r_u (1 + k1 r_u^2)`` once for the single point (edge, angle), with
    k2 = k3 = 0. Used only to build the "vendor FOV is right and the lens is barrel"
    bracket; a real calibration replaces it.
    """
    r_u = math.tan(math.radians(half_angle_deg))
    r_d = edge_px / f_px
    return (r_d / r_u - 1.0) / (r_u * r_u)


def derived_calib(name: str, sensor: SensorSpec, lens: LensSpec,
                  res: tuple[int, int], *, match_vendor_hfov: bool = False,
                  ) -> CameraCalibration:
    """Intrinsics from the optical spec alone — principal point at the image centre.

    UNMEASURED. Real units differ: the four measured OV2311s have principal points
    5-20 px off centre and focal lengths spread 0.5%. ``match_vendor_hfov`` fits the
    barrel ``k1`` that would stretch the horizontal field to the vendor's H figure.
    """
    w, h = res
    f = paraxial_focal_px(sensor, lens, res)
    k1 = 0.0
    if match_vendor_hfov:
        hfov = (lens.vendor_fov_dhv_deg or (None, None, None))[1]
        if hfov is None:
            raise ValueError(f"{lens.name}: no vendor HFOV to match")
        k1 = fit_barrel_k1(f, w / 2.0, hfov / 2.0)
    return _calib(name, [[f, 0.0, w / 2.0 - 0.5], [0.0, f, h / 2.0 - 0.5],
                         [0.0, 0.0, 1.0]], [k1, 0.0, 0.0, 0.0, 0.0], res)


# --- Rig 1: four OV2311, verbatim from robot_code.md §3 (cited per camera) -------------
# front_left  : src/config/cameras/a-bot/front_left.ts:18-25
# front_right : src/config/cameras/a-bot/front_right.ts:18-25
# rear_left   : src/config/cameras/a-bot/rear_left.ts:18-25
# rear_right  : src/config/cameras/a-bot/rear_right.ts:18-25
OV2311_CALIB: dict[str, CameraCalibration] = {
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

# --- Rig 2: five AR0234 (B0495) -------------------------------------------------------
AR0234_CAMERA_ORDER = ("front_left", "front_right", "rear_left", "rear_right",
                       "rear_left_out")


def ar0234_calib(res: tuple[int, int] = RIG_RES["ar0234_5cam"],
                 model: str = "efl") -> dict[str, CameraCalibration]:
    """The five-camera AR0234 rig's intrinsics. DERIVED, NOT MEASURED.

    Two models, because the vendor spec contradicts itself:

    ``"efl"``
        Rectilinear at f = 3.56 mm / 3 um = 1186.7 px, consistent with the module's own
        "low-distortion lens" claim. Gives 78.0 H / 53.6 V / 87.3 D.
    ``"vendor"``
        Same paraxial f plus the barrel k1 that stretches H to the quoted 85 deg. It
        then predicts 99.8 deg diagonal against a quoted 98 deg, but only 55.5 deg
        vertical against a quoted 69 deg — the vendor triple is not realisable by any
        radially symmetric lens on a 16:10 sensor.

    A checkerboard calibration on one physical unit settles it. Until then ``"efl"`` is
    the planning number and ``"vendor"`` the optimistic bracket.
    """
    if model not in ("efl", "vendor"):
        raise ValueError(f"model must be 'efl' or 'vendor', got {model!r}")
    return {
        n: derived_calib(n, AR0234, AR0234_LENS, res,
                         match_vendor_hfov=(model == "vendor"))
        for n in AR0234_CAMERA_ORDER
    }


_RIG_CALIB = {
    "ov2311_4cam": lambda: OV2311_CALIB,
    "ar0234_5cam": lambda: ar0234_calib(RIG_RES["ar0234_5cam"]),
    "ar0234_5cam_binned": lambda: ar0234_calib(RIG_RES["ar0234_5cam_binned"]),
}

CAMERA_CALIB: dict[str, CameraCalibration] = _RIG_CALIB[ACTIVE_RIG]()
