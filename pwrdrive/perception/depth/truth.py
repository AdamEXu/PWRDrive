"""Ground-truth RGB-D rendering for the depth-estimation research package.

Mirrors the private-renderer pattern of :class:`pwrdrive.render.cameras.FeedRenderer`:
:class:`TruthRenderer` owns a private ``mujoco.Renderer`` sized to the camera resolution
(800x600) and READS the sim's current ``MjData`` — it only ever draws, never advances
physics, so it is observation-only exactly like the display feeds. The GL context is
thread-bound, so construct it in the thread that will call ``render_rgbd``.

The RGB pass is the same symmetric-``fovy`` PINHOLE image the feed cameras render (no
lens distortion — depth work operates on pinhole frames per the package contract). The
depth pass is MuJoCo's linearized metric depth buffer, read from the SAME scene as the
RGB (one ``update_scene``; RGB rendered, then the depth-render flag toggled and the depth
read back, then toggled off) so ``rgb`` and ``depth_m`` are guaranteed to come from one
``MjData`` state.

MuJoCo depth convention (EMPIRICALLY VERIFIED)
----------------------------------------------
The package contract requires float32 (H, W) METRIC **z-depth** (distance along the
camera optical axis), with invalid pixels = ``np.inf``. Two things were checked directly
against known geometry (camera at the origin, a box wall at z = -5 filling the frame):

  * **Units / linearity.** MuJoCo's ``Renderer`` with ``enable_depth_rendering()`` returns
    metric distance in METERS (the wall's near face at 4.99 m read back as 4.990). It is
    already linearized — no OpenGL depth-buffer un-projection is needed on our side.
  * **z-depth vs ray-length.** A flat perpendicular wall reads the SAME value at the frame
    CENTER and at the CORNERS (4.990 everywhere). A euclidean ray length would grow toward
    the corners (longer slant rays); a constant reading proves MuJoCo returns **z-depth**
    (eye-space z), which is exactly the contract convention. **No conversion is applied.**

The one transform we DO apply: pixels that hit no geometry sit at the render far plane
(``model.vis.map.zfar * model.stat.extent`` metres — verified: a sky ray read back exactly
that product). Those, and any nonpositive readings, are mapped to ``np.inf`` to honor the
"invalid = inf" contract. (On macOS MuJoCo prints a benign
``ARB_clip_control unavailable ... depth accuracy will be limited`` note and slightly
perturbs the far-plane readback; the fractional far-plane threshold below absorbs that.)
"""

from __future__ import annotations

import mujoco
import numpy as np

from pwrdrive.render.cameras import CAMERA_RES, camera_name

# A pixel within this fraction of the far plane (or beyond) saw no geometry -> invalid.
# The depth buffer resolves about 0.3 % there.
_FAR_PLANE_TOL = 1e-2


class TruthRenderer:
    """Renders ground-truth pinhole RGB + metric z-depth for one robot's cameras.

    One shared ``mujoco.Renderer`` at the camera resolution (800x600), reused across the
    four cameras and toggled between color and depth passes. Like ``FeedRenderer`` this is
    a core CONSUMER: it reads the Sim's live ``MjData`` and never advances physics, so it
    behaves identically whatever produced the current sim state.
    """

    def __init__(self, sim, robot_index: int = 0):
        """``sim`` is a built :class:`pwrdrive.core.sim.Sim`; ``robot_index`` selects whose
        cameras to render. Construct in the thread that will call ``render_rgbd`` (the GL
        context is thread-bound)."""
        self._sim = sim
        self._robot_index = robot_index
        model = sim.model
        w, h = CAMERA_RES
        self._w, self._h = w, h
        self._renderer = mujoco.Renderer(model, height=h, width=w)
        # Far-plane distance (metres): sky/no-hit pixels read back at this value.
        self._far_m = float(model.vis.map.zfar * model.stat.extent)
        self._cam_ids: dict[str, int] = {}
        self._model = model

    @property
    def resolution(self) -> tuple[int, int]:
        return (self._w, self._h)

    @property
    def far_plane_m(self) -> float:
        """Render far-plane distance (metres); pixels at/beyond it are invalid (inf)."""
        return self._far_m

    def _cam_id(self, cam: str) -> int:
        cid = self._cam_ids.get(cam)
        if cid is None:
            name = camera_name(self._robot_index, cam)
            cid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, name)
            if cid < 0:
                raise RuntimeError(f"MJCF has no camera {name!r}")
            self._cam_ids[cam] = cid
        return cid

    def render_rgbd(self, cam: str) -> tuple[np.ndarray, np.ndarray]:
        """Render camera ``cam`` from the sim's CURRENT ``MjData`` (no physics advance).

        Returns ``(rgb, depth_m)`` where ``rgb`` is (600, 800, 3) uint8 RGB and ``depth_m``
        is (600, 800) float32 metric **z-depth** in metres (invalid pixels = ``np.inf``).
        Both come from a single ``update_scene`` so they share one physics state.
        """
        data = self._sim._data  # noqa: SLF001 (render is a core consumer, like FeedRenderer)
        return self.render_rgbd_from(data, cam)

    def render_rgbd_from(self, data, cam: str) -> tuple[np.ndarray, np.ndarray]:
        """Render ``cam`` from an explicit ``MjData`` (harness/test path). See
        :meth:`render_rgbd` for the return contract."""
        cid = self._cam_id(cam)
        self._renderer.update_scene(data, camera=cid)
        rgb = self._renderer.render().copy()
        self._renderer.enable_depth_rendering()
        try:
            raw = self._renderer.render()
            depth = self._to_z_depth_m(raw)
        finally:
            self._renderer.disable_depth_rendering()
        return rgb, depth

    def _to_z_depth_m(self, raw: np.ndarray) -> np.ndarray:
        """MuJoCo depth (already metric z-depth) -> contract float32 with inf for invalid.

        No convention conversion (verified z-depth in the module docstring); only the
        far-plane/nonpositive -> inf remap and dtype/contiguity guarantees."""
        depth = np.ascontiguousarray(raw, dtype=np.float32)
        invalid = (depth >= self._far_m * (1.0 - _FAR_PLANE_TOL)) | (depth <= 0.0)
        depth[invalid] = np.inf
        return depth

    def close(self) -> None:
        self._renderer.close()
