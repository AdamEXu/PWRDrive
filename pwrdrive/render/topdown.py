"""Offscreen orthographic top-down renderer (DESIGN §5).

Uses mujoco.Renderer against the fixed `topdown` orthographic camera baked into the
MJCF (pwrdrive.core.model). Returns RGB uint8 arrays. This module — NOT core — is the
only place that touches mujoco.Renderer, honoring the purity contract (DESIGN §3.0).
"""

from __future__ import annotations

import mujoco
import numpy as np

from pwrdrive.core.sim import Sim


class TopDownRenderer:
    """Renders the shared MuJoCo scene from the orthographic top-down camera.

    The renderer reads the Sim's model + live MjData. It never advances physics; it only
    draws the current state, so it works identically in live and replay modes.
    """

    def __init__(
        self,
        sim: Sim,
        width: int | None = None,
        height: int | None = None,
        *,
        model: mujoco.MjModel | None = None,
    ):
        """``model`` (optional) renders against a private model copy instead of the live
        ``sim.model`` — used by the decoupled render workers (pipeline.py), whose GL
        context + MjData must be independent of the physics thread. Construct in the
        thread that will call ``render*`` (GL contexts are thread-bound at creation)."""
        self._sim = sim
        self._model = sim.model if model is None else model
        r = sim.config.render
        self._width = width or r.width
        self._height = height or r.height
        self._renderer = mujoco.Renderer(self._model, height=self._height, width=self._width)
        self._cam_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, "topdown")
        if self._cam_id < 0:
            raise RuntimeError("MJCF has no 'topdown' camera")
        # Top-down driver aids (alliance topplate + heading nose) live in render group 4
        # so the perception cameras never see them (they don't exist on the real robot).
        # This view opts in; groups 0-2 stay at the MuJoCo defaults.
        self._scene_option = mujoco.MjvOption()
        self._scene_option.geomgroup[4] = 1

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    def render(self) -> np.ndarray:
        """Render the current sim state to an (H, W, 3) uint8 RGB array."""
        # Access the live MjData via the Sim's private handle — render layer is allowed
        # to read core state (dependency rule: render imports core).
        return self.render_from(self._sim._data)  # noqa: SLF001  (render is a core consumer)

    def render_from(self, data: mujoco.MjData) -> np.ndarray:
        """Render from an explicit MjData (a render worker's private snapshot-synced
        data — see pipeline.sync_render_data) to an (H, W, 3) uint8 RGB array."""
        self._renderer.update_scene(data, camera=self._cam_id, scene_option=self._scene_option)
        return self._renderer.render()

    def close(self) -> None:
        self._renderer.close()
