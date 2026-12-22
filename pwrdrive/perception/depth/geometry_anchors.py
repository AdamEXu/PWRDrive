"""GPS-delocalized metric anchors: estimated global pose + known static field geometry.

This is the anchoring approach from the team design discussion (Denis): do NOT anchor the
relative-depth output to AprilTags seen in-frame — a tag is not always fully visible, and
the network's value AT a tag is a single noisy sample. Instead use the fused global pose
("GPS", the pos-extrapolator output on the real robot) to *delocalize* the depth map
against the known static field: given an estimated robot pose, the field CAD tells us the
metric z-depth of every pixel that lands on static structure (walls, hub, towers, floor).
Those pixels become dense metric anchors for the same scale/shift fit in ``align`` —
hundreds of them, spread from near floor to far wall, with zero tags required in frame.

Mechanically: :class:`FieldGeometryAnchorSource` owns a PRIVATE ``MjData`` on the shared
model — a frozen tableau in which robot0 is teleported to the *estimated* pose and every
other dynamic body (other robots, all fuel) is dropped below the floor. Rendering the
depth pass of that tableau yields the predicted static-world z-depth from the estimated
pose. This is prior knowledge a real robot legitimately carries (the field model + its own
pose estimate), NOT sim-truth leakage: dynamic objects are hidden precisely because the
real robot would not know them.

Robustness comes from the fit, not the source: pixels where the REAL image contains a
robot (or other unknown object) get a predicted depth of "the wall behind it" — the
prediction/measurement mismatch is huge there, and ``fit_scale_shift(robust=True)``'s
Huber IRLS rejects them as outliers, provided the majority of sampled anchors land on
actually-visible static structure. Depth-discontinuity pixels are excluded up front
(``edge_margin_px``) because a small pose error shifts silhouette edges by many meters of
predicted depth; large flat surfaces are pose-error tolerant.

Observation-only, like every consumer in this package: private data, ``mj_forward`` only,
never a physics step.
"""

from __future__ import annotations

import mujoco
import numpy as np

from pwrdrive.perception.depth.anchors import Anchor
from pwrdrive.perception.depth.truth import TruthRenderer

# Dynamic bodies are parked this far below the floor in the tableau (the opaque floor
# plane occludes them from any above-floor camera).
_HIDE_Z = -5.0

# A predicted-depth pixel whose local gradient exceeds this (meters per pixel) sits on a
# depth discontinuity (silhouette edge) — excluded from anchoring by default.
_EDGE_GRAD_M_PER_PX = 0.15


class FieldGeometryAnchorSource:
    """Predicted static-field depth + anchor sampling from an ESTIMATED robot pose.

    One private ``MjData`` + one :class:`TruthRenderer` (own GL context — construct in the
    thread that will call it), reused across calls. The source sim is only read once, at
    construction, to inherit settled free-joint heights.
    """

    def __init__(self, sim, robot_index: int = 0):
        model = sim.model
        self._model = model
        self._robot_index = robot_index
        self._data = mujoco.MjData(model)
        self._data.qpos[:] = sim._data.qpos  # noqa: SLF001 (settled z / joint layout)

        # Free joints: robot_index keeps its slot (teleported per call); every other free
        # joint (other robots AND fuel) is parked below the floor once, here.
        self._pose_adr: int | None = None
        for jid in range(model.njnt):
            if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            adr = int(model.jnt_qposadr[jid])
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if name == f"robot{robot_index}_free":
                self._pose_adr = adr
            else:
                self._data.qpos[adr + 2] = _HIDE_Z
        if self._pose_adr is None:
            raise RuntimeError(f"model has no joint robot{robot_index}_free")
        self._settled_z = float(self._data.qpos[self._pose_adr + 2])
        mujoco.mj_forward(model, self._data)

        # TruthRenderer only reads sim.model at construction; renders go through
        # render_rgbd_from with OUR private data.
        self._renderer = TruthRenderer(sim, robot_index=robot_index)

    # -- prediction -----------------------------------------------------------------------

    def predicted_depth(self, est_pose: tuple[float, float, float], cam: str) -> np.ndarray:
        """Predicted static-world z-depth (600, 800) float32 from ``est_pose`` = (x, y, yaw).

        Renders camera ``cam`` of the tableau with robot0 at the estimated pose and all
        dynamic bodies hidden. Invalid (sky / no static geometry) pixels are ``np.inf``.
        """
        x, y, yaw = est_pose
        qa = self._pose_adr
        self._data.qpos[qa + 0] = x
        self._data.qpos[qa + 1] = y
        self._data.qpos[qa + 2] = self._settled_z
        half = yaw / 2.0
        self._data.qpos[qa + 3 : qa + 7] = (np.cos(half), 0.0, 0.0, np.sin(half))
        mujoco.mj_forward(self._model, self._data)
        _, depth = self._renderer.render_rgbd_from(self._data, cam)
        return depth

    # -- anchoring ------------------------------------------------------------------------

    def anchors(
        self,
        est_pose: tuple[float, float, float],
        cam: str,
        *,
        n: int = 200,
        rng: np.random.Generator | None = None,
        edge_margin_px: int = 2,
        max_depth_m: float = 30.0,
    ) -> list[Anchor]:
        """Sample ``n`` metric anchors from the predicted static-field depth at ``est_pose``.

        Pixels on predicted depth discontinuities (silhouette edges, where a small pose
        error means meters of predicted-depth error) are excluded: gradient magnitude over
        ``_EDGE_GRAD_M_PER_PX``, dilated by ``edge_margin_px``. The survivors are sampled
        stratified over inverse depth (near and far both represented — the spread is what
        makes scale observable). Returns fewer than ``n`` only if few pixels survive.
        """
        depth = self.predicted_depth(est_pose, cam)
        valid = np.isfinite(depth) & (depth > 0) & (depth <= max_depth_m)
        if not valid.any():
            return []

        # Discontinuity mask on the predicted depth (inf-safe: gradients touching invalid
        # pixels come out non-finite and are excluded with the edges).
        d = np.where(valid, depth, np.nan)
        gy, gx = np.gradient(d)
        grad = np.hypot(gx, gy)
        edge = ~np.isfinite(grad) | (grad > _EDGE_GRAD_M_PER_PX)
        if edge_margin_px > 0:
            k = 2 * edge_margin_px + 1
            # cheap binary dilation via a sliding maximum (no scipy dependency)
            pad = np.pad(edge, edge_margin_px, mode="edge")
            windows = np.lib.stride_tricks.sliding_window_view(pad, (k, k))
            edge = windows.any(axis=(-2, -1))
        good = valid & ~edge
        vs, us = np.nonzero(good)
        if vs.size == 0:
            return []

        rng = np.random.default_rng(0) if rng is None else rng
        depths = depth[vs, us]
        # Stratified over INVERSE depth (the fit lives in inverse-depth space).
        order = np.argsort(1.0 / depths, kind="stable")
        bins = np.array_split(order, min(n, vs.size))
        idx = np.array([b[rng.integers(b.size)] for b in bins if b.size > 0])
        return [
            Anchor(u=float(us[i]), v=float(vs[i]), depth_m=float(depths[i]), source="geometry")
            for i in idx
        ]

    def close(self) -> None:
        self._renderer.close()
