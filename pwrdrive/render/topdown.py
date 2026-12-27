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
        from pwrdrive.render.static_meshes import StaticMeshRenderer

        self._sim = sim
        self._model = sim.model if model is None else model
        r = sim.config.render
        self._width = width or r.width
        self._height = height or r.height
        self._renderer = StaticMeshRenderer(
            self._model, height=self._height, width=self._width, shadows=False
        )
        self._cam_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, "topdown")
        if self._cam_id < 0:
            raise RuntimeError("MJCF has no 'topdown' camera")
        self._scene_option = mujoco.MjvOption()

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
        # Shadows are a per-SCENE render flag, so one shadow-casting model can serve
        # shadowed camera feeds and an unshadowed top-down view at the same time. The
        # top-down view opts out unconditionally: a shadow cast by a fixture 9 m up onto
        # a scene viewed from straight above is hidden under the object that cast it, and
        # it costs 21 ms/frame per casting light (measured, 1600x900: 39.2 ms with one
        # caster against 17.8 ms with the flag off, on the same model).
        self._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        return self._renderer.render()

    def close(self) -> None:
        self._renderer.close()
