"""Robot camera mounts + perspective feed rendering (DESIGN §5, step 5 deliverable 4).

Four OV2311 cameras per robot at the real mounts, rendered offscreen at 800x600 for
the side-panel feeds. This module is the ``render``-side home for everything
camera-feed: the mount reconciliation (below), the MJCF camera element data, the
fovy-from-intrinsics math, and the offscreen ``FeedRenderer``. Core stays display-free
— the camera MJCF elements are data emitted by ``core.model`` from the tables here.

Camera-mount reconciliation (the milestone gate, DESIGN §5 / §10)
----------------------------------------------------------------
Two independent sources describe the four cameras, in two DIFFERENT frames:

1. **Robot-code config extrinsics** (``robot_code.md`` §3), in the robot-code frame
   (x forward, y left, yaw CCW). 2D only — z and pitch are absent (z=0 placeholders):

       front_left   (x=+0.0813, y=+0.324,  yaw = +45.000 deg)
       front_right  (x=+0.136,  y=-0.324,  yaw = -52.904 deg)
       rear_left    (x=-0.0813, y=+0.324,  yaw = +135.000 deg)
       rear_right   (x=-0.297,  y=-0.297,  yaw = +225.000 deg  == -135 deg)

2. **CAD ``CameraPlate`` world poses** measured from ``Robot-Full.glb`` (robot GLB
   Z-up frame), giving the mount HEIGHT (z) and confirming pitch. Three plates were
   modeled for four cameras; all plates are perfectly vertical (their local up axis
   has world-Z component ~0), so **pitch = 0** for every camera:

       Plate A  (x=+0.313, y=+0.081, z=0.475)  horizontal axis at 127.1 deg
       Plate B  (x=-0.296, y=+0.299, z=0.253)  horizontal axis at -135.0 deg
       Plate C  (x=+0.313, y=-0.066, z=0.494)  horizontal axis at  +52.9 deg

**Frame relation.** The CAD frame's horizontal (in-plane) axis and the robot-code
yaw are related by a reflection: ``yaw_robotcode = -axis_cad`` (mirror about the
robot x-axis; y is likewise mirrored). The anchor is the **52.9 deg signature**,
which appears in BOTH sources: Plate C's axis is +52.9 deg and ``front_right``'s
config yaw is -52.904 deg, and indeed ``-(+52.9) = -52.9`` reproduces the config
yaw. That pins **Plate C <-> front_right**. The plate/camera assignment then follows
from geometry (front plates have x=+0.313 > 0; the sole rear plate has x=-0.296 < 0):

    front_right  <-  Plate C  (52.9 deg signature; front, -y)     z = 0.494
    front_left   <-  Plate A  (the other front plate; front, +y)  z = 0.475
    rear_right   <-  Plate B  (x=-0.297 config ~= -0.296 CAD)     z = 0.253
    rear_left    <-  (unmatched; borrows its pair's plate height) z = 0.253

**Final mounts = config (x, y, yaw) + CAD-derived z + pitch 0** — exactly per the
milestone spec. The config x/y/yaw are authoritative for the mount; the CAD supplies
only the mount height. ``tests/test_cameras.py`` asserts the documented mapping
(the ``-axis_cad`` relation on the 52.9 anchor reproduces the config yaw) and the
per-camera z assignment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

# --- Camera intrinsics (robot_code.md §3, active A-bot OV2311 cameras) ---------------
# K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]; resolution 800x600. fovy is derived from
# fy + image height (see fovy_from_intrinsics); do NOT hardcode the angle.
CAMERA_RES = (800, 600)  # (width, height) px

# fy per camera (K[1][1]); the others are within ~0.5% so the shared 600px height
# yields ~66.8 deg vertical fovy for all four.
_CAMERA_FY = {
    "front_left": 455.171,
    "front_right": 454.6447,
    "rear_left": 457.1069,
    "rear_right": 456.5886,
}

# --- Config extrinsics (robot-code frame; robot_code.md §3) --------------------------
# (x_forward, y_left, yaw_rad). z and pitch absent in config (2D pose stack).
_CONFIG_EXTRINSICS = {
    "front_left": (0.0813, 0.324, math.radians(45.0)),
    "front_right": (0.136, -0.324, math.radians(-52.904)),
    "rear_left": (-0.0813, 0.324, math.radians(135.0)),
    "rear_right": (-0.297, -0.297, math.radians(225.0)),
}

# --- CAD CameraPlate world poses (robot GLB Z-up frame) ------------------------------
# label -> (x, y, z, horizontal_axis_deg). Measured from Robot-Full.glb.
CAD_PLATES = {
    "A": (0.3127, 0.0807, 0.4747, 127.1),
    "B": (-0.2958, 0.2992, 0.2527, -135.0),
    "C": (0.3127, -0.0658, 0.4937, 52.9),
}

# Reconciled plate assignment (see module docstring). camera -> plate label.
CAMERA_PLATE = {
    "front_right": "C",  # 52.9 deg signature anchor
    "front_left": "A",
    "rear_right": "B",
    "rear_left": "B",  # unmatched camera borrows its pair (rear) plate's height
}

# Fixed camera order for the feed panel (top-to-bottom).
CAMERA_ORDER = ("front_left", "front_right", "rear_left", "rear_right")


def fovy_from_intrinsics(fy: float, image_height: int) -> float:
    """Vertical field of view (radians) for a pinhole camera: 2*atan((h/2)/fy).

    MuJoCo's perspective ``fovy`` is this vertical angle in degrees; we compute it from
    the intrinsic focal length + resolution (robot_code.md §3) rather than hardcoding.
    """
    return 2.0 * math.atan((image_height / 2.0) / fy)


def fovy_degrees(camera: str, image_height: int = CAMERA_RES[1]) -> float:
    """fovy in DEGREES for ``camera`` (MJCF ``fovy`` attribute)."""
    return math.degrees(fovy_from_intrinsics(_CAMERA_FY[camera], image_height))


@dataclass(frozen=True)
class CameraMount:
    """A reconciled camera mount in the robot body frame (x forward, y left, z up)."""

    name: str
    x: float
    y: float
    z: float
    yaw: float  # rad, about +z (robot-code CCW)
    pitch: float  # rad, about +y (0 = level; all plates vertical)
    fovy_deg: float

    def quat(self) -> tuple[float, float, float, float]:
        """MuJoCo body-frame quaternion (w, x, y, z) orienting the camera.

        MuJoCo cameras look down their local -Z with local +Y up. We want the camera to
        look along the robot-frame heading (yaw about +z from +x), level (pitch 0). The
        composition is: rotate the camera's -Z to the horizontal heading direction.
        Built as yaw(about z) * pitch(about y) * (base that aims -Z forward, +Y up).
        """
        # Base orientation: camera local -Z -> robot +x, local +Y -> robot +z.
        # That is a -90 deg rotation about the world x then ... build via basis directly.
        # Forward (robot frame) after yaw+pitch:
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        # camera forward axis f (where -Z points): yaw in xy-plane, pitch tilts z.
        f = np.array([cy * cp, sy * cp, sp])
        # up axis ~ world z, orthogonalized against f.
        up = np.array([0.0, 0.0, 1.0])
        up = up - f * float(np.dot(up, f))
        if np.linalg.norm(up) < 1e-9:
            up = np.array([0.0, 1.0, 0.0])
        up = up / np.linalg.norm(up)
        right = np.cross(f, up)  # camera +X
        # MuJoCo camera frame columns: X=right, Y=up, Z=-forward.
        rot = np.column_stack([right, up, -f])
        return _mat_to_quat(rot)


def _mat_to_quat(m: np.ndarray) -> tuple[float, float, float, float]:
    """Rotation matrix -> (w, x, y, z) quaternion."""
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return (w, x, y, z)


def reconciled_mounts() -> dict[str, CameraMount]:
    """The four reconciled camera mounts (see module docstring). Final mount =
    config (x, y, yaw) + CAD-derived z + pitch 0."""
    mounts: dict[str, CameraMount] = {}
    for name in CAMERA_ORDER:
        x, y, yaw = _CONFIG_EXTRINSICS[name]
        plate = CAD_PLATES[CAMERA_PLATE[name]]
        z = plate[2]
        mounts[name] = CameraMount(
            name=name,
            x=x,
            y=y,
            z=z,
            yaw=yaw,
            pitch=0.0,  # all CAD plates perfectly vertical
            fovy_deg=fovy_degrees(name),
        )
    return mounts


def camera_name(robot_index: int, cam: str) -> str:
    """MJCF camera element name for ``cam`` on ``robot<robot_index>``."""
    return f"robot{robot_index}_cam_{cam}"


class FeedRenderer:
    """Renders the four perspective camera feeds for one robot offscreen (DESIGN §5).

    One shared ``mujoco.Renderer`` sized to the camera resolution (800x600), reused
    across the four cameras. Like ``TopDownRenderer`` this is a core CONSUMER: it reads
    the Sim's live MjData and only ever draws — never advances physics — so it works
    identically in live and replay. Instantiated only for robots configured with
    cameras (``RobotEntry.cameras`` / default robot0).
    """

    def __init__(self, sim, robot_index: int, *, model: mujoco.MjModel | None = None):
        """``model`` (optional) renders against a private model copy instead of the live
        ``sim.model`` — used by the decoupled render workers (pipeline.py). Construct in
        the thread that will call ``render*`` (GL contexts are thread-bound)."""
        self._sim = sim
        self._robot_index = robot_index
        m = sim.model if model is None else model
        w, h = CAMERA_RES
        self._w, self._h = w, h
        self._renderer = mujoco.Renderer(m, height=h, width=w)
        self._cam_ids: dict[str, int] = {}
        for cam in CAMERA_ORDER:
            name = camera_name(robot_index, cam)
            cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, name)
            if cid < 0:
                raise RuntimeError(f"MJCF has no camera {name!r}")
            self._cam_ids[cam] = cid

    @property
    def resolution(self) -> tuple[int, int]:
        return (self._w, self._h)

    def render(self, cam: str) -> np.ndarray:
        """Render one camera ``cam`` to an (H, W, 3) uint8 RGB array."""
        data = self._sim._data  # noqa: SLF001 (render is a core consumer)
        return self.render_from(data, cam)

    def render_from(self, data, cam: str) -> np.ndarray:
        """Render camera ``cam`` from an explicit MjData (a render worker's private
        snapshot-synced data — see pipeline.sync_render_data)."""
        self._renderer.update_scene(data, camera=self._cam_ids[cam])
        return self._renderer.render()

    def render_all(self) -> dict[str, np.ndarray]:
        """Render all four feeds (in ``CAMERA_ORDER``)."""
        return {cam: self.render(cam) for cam in CAMERA_ORDER}

    def close(self) -> None:
        self._renderer.close()
