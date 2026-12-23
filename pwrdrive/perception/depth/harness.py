"""Static-scene capture harness for the depth-estimation experiments.

Builds ONE headless, mesh-enabled sim plus ONE :class:`TruthRenderer` and reuses them
across grabs. It is the experiment fixture: teleport robots to chosen poses, then grab
paired pinhole-RGB + ground-truth-depth frames for a camera. Everything here is
observation-only — robots are placed by writing the free-joint qpos and calling
``mj_forward`` (the same mechanism ``Sim.reset`` uses to stage a pose), and depth/RGB are
rendered without ever advancing physics.

Robot placement is legitimate, not a hack: each robot ``i`` has a single free joint
``robot<i>_free`` whose qpos slot is ``[x, y, z, qw, qx, qy, qz]``. ``place_robots``
writes the requested planar pose (keeping the robot's settled z and level attitude, yaw
about +z only) and calls ``mujoco.mj_forward`` to recompute body transforms — exactly the
"write qpos, then forward" staging path in ``Sim.reset``. No solver step runs, so no
physics invariant is perturbed; the scene is a frozen tableau for rendering.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from pwrdrive.perception.depth.truth import TruthRenderer

OPEN_CARPET = (2.4, 5.5585, 0.0)  # x, y, yaw of the lone robot when no config places it


@dataclass
class FrameRecord:
    """One captured frame: pinhole RGB + ground-truth z-depth + provenance.

    ``rgb`` is (600, 800, 3) uint8, ``depth_gt`` is (600, 800) float32 metric z-depth
    (invalid = inf), ``robot_pose`` is robot0's ``(x, y, yaw)`` at capture, ``t`` the sim
    time (seconds)."""

    cam: str
    rgb: np.ndarray
    depth_gt: np.ndarray
    robot_pose: tuple[float, float, float]
    t: float


def _yaw_to_quat(yaw: float) -> np.ndarray:
    """(w, x, y, z) quaternion for a rotation ``yaw`` about +z (MuJoCo free-joint order)."""
    return np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], dtype=np.float64)


def _quat_to_yaw(quat: np.ndarray) -> float:
    w, x, y, z = quat
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


class StaticScene:
    """A frozen, headless capture scene: one sim + one reused ``TruthRenderer``.

    Construct with :meth:`build` (which enables meshes when the CAD build cache exists),
    optionally teleporting robots to chosen poses, then call :meth:`grab` per camera.
    """

    def __init__(self, sim, renderer: TruthRenderer, robot_index: int = 0):
        self._sim = sim
        self._renderer = renderer
        self._robot_index = robot_index
        model = sim.model
        # Free-joint qpos base address per robot (robot<i>_free), derived independently of
        # Sim internals the same way Sim.__init__ does.
        self._qpos_adr: list[int] = []
        for i in range(sim.config.num_robots):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"robot{i}_free")
            if jid < 0:
                raise RuntimeError(f"model has no joint robot{i}_free")
            self._qpos_adr.append(int(model.jnt_qposadr[jid]))

    # -- construction -------------------------------------------------------------------

    @classmethod
    def build(
        cls,
        *,
        config: str | None = None,
        place_robots: list[tuple[int, float, float, float]] = [],
    ) -> StaticScene:
        """Build a headless mesh-enabled sim, optionally teleport robots, return the scene.

        ``config`` is a config path (None = default). Meshes are force-enabled when the CAD
        build cache is present (feeds/tags need real meshes); otherwise the primitive path
        is used. ``place_robots`` is a list of ``(robot_index, x, y, yaw)`` applied AFTER
        reset (see :meth:`place_robots`). One sim + one ``TruthRenderer`` are created here
        and reused for every subsequent ``grab``.
        """
        from pwrdrive.app.cli import _build_cache_present, _try_build_visual
        from pwrdrive.config import load_config
        from pwrdrive.core.sim import Sim

        cfg = load_config(config)
        if _build_cache_present():
            cfg = cfg.model_copy(
                update={"render": cfg.render.model_copy(update={"meshes": True})}
            )
        visual = _try_build_visual(cfg)
        sim = Sim(cfg, visual=visual)
        sim.reset(cfg.seed)
        renderer = TruthRenderer(sim, robot_index=0)
        scene = cls(sim, renderer, robot_index=0)
        if config is None:
            scene.place_robots([(0, *OPEN_CARPET)])
        if place_robots:
            scene.place_robots(place_robots)
        return scene

    # -- placement ----------------------------------------------------------------------

    def place_robots(self, placements: list[tuple[int, float, float, float]]) -> None:
        """Teleport robots to ``(robot_index, x, y, yaw)`` poses, then ``mj_forward``.

        Writes each robot's free-joint qpos planar pose (x, y, yaw about +z), preserving
        that robot's current z and level attitude. This is the same "write qpos, forward"
        staging path ``Sim.reset`` uses — no physics step, so no invariant is disturbed.
        """
        data = self._sim._data  # noqa: SLF001 (harness owns the frozen scene)
        for robot_i, x, y, yaw in placements:
            qa = self._qpos_adr[robot_i]
            data.qpos[qa + 0] = x
            data.qpos[qa + 1] = y
            data.qpos[qa + 3 : qa + 7] = _yaw_to_quat(yaw)
        mujoco.mj_forward(self._sim.model, data)

    def robot_pose(self, robot_index: int | None = None) -> tuple[float, float, float]:
        """Current ``(x, y, yaw)`` of ``robot_index`` (default the scene's primary robot)."""
        i = self._robot_index if robot_index is None else robot_index
        qa = self._qpos_adr[i]
        data = self._sim._data  # noqa: SLF001
        return (
            float(data.qpos[qa + 0]),
            float(data.qpos[qa + 1]),
            _quat_to_yaw(data.qpos[qa + 3 : qa + 7]),
        )

    # -- capture ------------------------------------------------------------------------

    def grab(self, cam: str) -> FrameRecord:
        """Render ``cam`` (pinhole RGB + ground-truth z-depth) from the frozen scene."""
        rgb, depth = self._renderer.render_rgbd(cam)
        data = self._sim._data  # noqa: SLF001
        return FrameRecord(
            cam=cam,
            rgb=rgb,
            depth_gt=depth,
            robot_pose=self.robot_pose(),
            t=float(data.time),
        )

    def close(self) -> None:
        self._renderer.close()


# --------------------------------------------------------------------------------------
# npz persistence
# --------------------------------------------------------------------------------------


def save_frames(path: str | Path, records: list[FrameRecord]) -> None:
    """Save ``records`` to a single compressed .npz (rgb uint8, depth float32).

    Keys are namespaced per record index: ``i_cam``, ``i_rgb``, ``i_depth``, ``i_pose``,
    ``i_t``. Round-trips exactly through :func:`load_frames`."""
    arrays: dict[str, np.ndarray] = {"n": np.array(len(records), dtype=np.int64)}
    for i, rec in enumerate(records):
        arrays[f"{i}_cam"] = np.array(rec.cam)
        arrays[f"{i}_rgb"] = np.ascontiguousarray(rec.rgb, dtype=np.uint8)
        arrays[f"{i}_depth"] = np.ascontiguousarray(rec.depth_gt, dtype=np.float32)
        arrays[f"{i}_pose"] = np.array(rec.robot_pose, dtype=np.float64)
        arrays[f"{i}_t"] = np.array(rec.t, dtype=np.float64)
    np.savez_compressed(str(path), **arrays)


def load_frames(path: str | Path) -> list[FrameRecord]:
    """Load records saved by :func:`save_frames`."""
    records: list[FrameRecord] = []
    with np.load(str(path), allow_pickle=False) as npz:
        n = int(npz["n"])
        for i in range(n):
            pose = npz[f"{i}_pose"]
            records.append(
                FrameRecord(
                    cam=str(npz[f"{i}_cam"]),
                    rgb=npz[f"{i}_rgb"],
                    depth_gt=npz[f"{i}_depth"],
                    robot_pose=(float(pose[0]), float(pose[1]), float(pose[2])),
                    t=float(npz[f"{i}_t"]),
                )
            )
    return records
