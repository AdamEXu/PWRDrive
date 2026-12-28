"""Sim-side camera frame export for perception-in-the-loop (perception_plan.md §2, Wave C).

The sim is the robot's BODY. This service renders the four configured OV2311 cameras of
``robot0`` at the REAL intrinsics + lens distortion and hands each frame to a
``FrameSink`` — the infra feeder adapts onto that sink and streams the frames (MJPEG,
800x600, wall-clock stamped) into the emulated Pis, where the team's UNMODIFIED
``april-server`` undistorts and detects tags. The pose therefore comes out of the real
pipeline, never from sim ground truth.


Distortion math (the fidelity linchpin)
---------------------------------------
The real backend UNDISTORTS every frame with ``cv2.undistort(K, dist)`` before
detection. Our offscreen MuJoCo render is a *pinhole* image (no lens distortion). So to
round-trip correctly we must ship a *distorted* image whose undistortion recovers the
pinhole render — i.e. we apply ``distort(pinhole_render)``.

We build a per-camera ``cv2.remap`` LUT that produces the distorted output. ``cv2.remap``
computes ``dst(u_d, v_d) = src(map_x(u_d, v_d), map_y(u_d, v_d))``, so for each
DESTINATION (distorted-image) pixel ``q = (u_d, v_d)`` the LUT must give the SOURCE
(pinhole) pixel ``p`` to sample.

The relation to invert is the FORWARD Brown-Conrady distortion (the exact model, and
coefficient ordering ``[k1, k2, p1, p2, k3]``, that ``cv2.undistort`` applies):

    with normalized  x = (u - cx)/fx,  y = (v - cy)/fy,  r² = x² + y²:
      radial = 1 + k1·r² + k2·r⁴ + k3·r⁶
      x_d = x·radial + 2·p1·x·y + p2·(r² + 2·x²)
      y_d = y·radial + p1·(r² + 2·y²) + 2·p2·x·y
      forward_distort(p_pinhole) = (fx·x_d + cx, fy·y_d + cy)

``cv2.undistort`` samples the DISTORTED input at ``forward_distort(p)`` to fill output
pixel ``p``; i.e. ``pinhole(p) = distorted(forward_distort(p))``. Our distorted image must
therefore satisfy ``distorted(forward_distort(p)) = pinhole(p)`` for every ``p`` — meaning
for a distorted pixel ``q`` we sample the pinhole at ``p`` where ``forward_distort(p) = q``,
i.e. **``p = INVERSE-distort(q)``**. Applying the *forward* model to ``q`` directly (the
naive reading) is off by the full distortion (measured ~3 px at 800×600) — the map must be
the inverse.

We compute that inverse per pixel with ``cv2.undistortPoints(q_grid, K, dist, P=K)``, which
runs the same Newton iteration ``cv2.undistort`` uses internally to solve
``forward_distort(p) = q`` for ``p`` (in pixels, since ``P=K``). ``map_x/map_y`` are the
resulting ``p`` coordinates. This makes ``cv2.undistort(distort(render))`` the identity on
the pinhole render to well under a pixel (verified: central-80% blob-centroid round-trip
RMS ≈ 0.013 px, max ≈ 0.03 px, in ``tests/test_perception_export.py``).

Edge behavior: near the frame edge the distorted ray maps outside the pinhole render and
``remap`` samples the constant black border; the real cameras see a slightly larger FOV
there, so the extreme edges are the one region the round-trip cannot fully recover — hence
the fidelity gate is scoped to the central 80% (tags live well inside that, and the tag
detector rejects partially-cropped tags anyway).


FrameSink contract (for the infra feeder)
------------------------------------------
``FrameExport`` never knows about transport. It pushes finished frames to a ``FrameSink``:

    class FrameSink(Protocol):
        def push(self, camera_name: str, frame_bgr: np.ndarray, t_wall: float) -> None: ...
        def close(self) -> None: ...            # optional; default no-op

Contract the feeder can rely on:
  * ``camera_name`` is one of the configured camera names (``front_left`` … ``rear_right``),
    matching the team's config sensor ids exactly.
  * ``frame_bgr`` is a C-contiguous ``uint8`` ``ndarray`` of shape ``(600, 800, 3)`` in
    **BGR** channel order (OpenCV convention — the same layout ``cscore`` hands the real
    ``CvSink``), already lens-distorted. The feeder MUST NOT mutate it in place; it may
    JPEG-encode / copy / enqueue it. A fresh array is produced per frame, so holding a
    reference across ``push`` calls is safe.
  * ``t_wall`` is a POSIX ``time.time()`` capture timestamp (seconds, float) — wall-clock,
    matching how the real stack stamps frames at publish (backend_recon §1). Timestamps
    are monotonically non-decreasing across successive ``push`` calls for a given camera.
  * ``push`` is called from the FrameExport worker thread (one thread; cameras are pushed
    sequentially per rendered frame). It must be cheap / non-blocking-ish: a slow sink
    slows the export rate but never the physics loop (the export consumes qpos snapshots
    off the render pipeline's bus, exactly like the display feeds — it never touches the
    physics loop or the live ``MjData``). Exceptions from ``push`` are surfaced on the
    worker's ``error`` (fail-loud), not swallowed.

Two sinks are provided: ``LocalDirSink`` (debug — writes JPEGs to a directory) and
``CallbackSink`` (wraps a plain ``callable(name, frame, t)`` — the feeder adapts onto
this; the feeder process may also import this module in-process, which is why this file
stays dependency-light: numpy + cv2 only, no MuJoCo at module import).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from pwrdrive.perception.calibration import CAMERA_CALIB, CameraCalibration

# --------------------------------------------------------------------------------------
# Distortion LUTs
# --------------------------------------------------------------------------------------


def build_distort_maps(calib: CameraCalibration) -> tuple[np.ndarray, np.ndarray]:
    """Per-camera ``(map_x, map_y)`` float32 LUTs that turn a pinhole render into the
    real distorted image via ``cv2.remap`` (see the module docstring for the derivation).

    For each DESTINATION (distorted-image) pixel ``q`` the map gives the SOURCE (pinhole)
    pixel ``p`` to sample, where ``forward_distort(p) = q``. That ``p = inverse-distort(q)``
    is exactly ``cv2.undistortPoints(q, K, dist, P=K)`` — the same Newton solve
    ``cv2.undistort`` runs internally — so ``cv2.undistort(remap(pinhole, map_x, map_y))``
    recovers ``pinhole`` to well under a pixel. Applying the forward model to ``q`` directly
    would be off by the full distortion; the inverse is what makes the round-trip exact.

    The maps are ``(H, W)`` float32.
    """
    K, dist = calib.K, calib.dist
    w, h = calib.width, calib.height
    vs, us = np.mgrid[0:h, 0:w]  # destination (distorted) pixel grid
    q = np.stack([us.ravel(), vs.ravel()], axis=1).astype(np.float32).reshape(-1, 1, 2)
    # Inverse of the forward-distortion model, per pixel, in pixel units (P=K).
    p = cv2.undistortPoints(q, K, dist, P=K).reshape(h, w, 2)
    return p[:, :, 0].astype(np.float32), p[:, :, 1].astype(np.float32)


class Distorter:
    """Applies a camera's precomputed distort LUT to a pinhole frame.

    Holds the ``(map_x, map_y)`` for one camera; ``apply`` runs a single ``cv2.remap``.
    Input/output are BGR ``uint8`` ``(H, W, 3)``. Edge pixels whose source falls outside
    the pinhole frame sample the constant black border (see module docstring).
    """

    def __init__(self, calib: CameraCalibration):
        self.calib = calib
        self.map_x, self.map_y = build_distort_maps(calib)

    def apply(self, pinhole_bgr: np.ndarray) -> np.ndarray:
        return cv2.remap(
            pinhole_bgr,
            self.map_x,
            self.map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )


# --------------------------------------------------------------------------------------
# Tag visibility (the E2E kill-switch hook — visual-only, physics untouched)
# --------------------------------------------------------------------------------------


class TagVisibility:
    """Toggles the AprilTag panels' visibility on ONE render model (visual-only).

    The E2E acceptance kill-switch (perception_plan.md §6.3): hiding the tags starves the
    real april-server of detections, so the extrapolator degrades to pure odometry drift;
    re-showing them lets it snap back — proving the pose comes from vision. Implementation:
    the tag panels are the ``tag<ID>_panel`` geoms (assets/scene.py); moving them to geom
    group 3 removes them from the renderer's default visible groups (0-2), and restoring
    their original group brings them back BIT-identically (verified empirically). Only the
    passed (render-copy) model is touched — never physics state, contacts, or the sim RNG.
    """

    def __init__(self, model) -> None:
        import mujoco

        self._model = model
        self._orig: dict[int, int] = {}
        for gid in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
            if name and name.startswith("tag") and name.endswith("_panel"):
                self._orig[gid] = int(model.geom_group[gid])
        self._visible = True

    @property
    def tag_geom_count(self) -> int:
        return len(self._orig)

    def set(self, visible: bool) -> None:
        if visible == self._visible:
            return
        for gid, orig in self._orig.items():
            self._model.geom_group[gid] = orig if visible else 3
        self._visible = visible


# --------------------------------------------------------------------------------------
# FrameSink interface + two concrete sinks
# --------------------------------------------------------------------------------------


@runtime_checkable
class FrameSink(Protocol):
    """Handoff target for exported frames (see the module docstring for the full contract).

    ``push(camera_name, frame_bgr, t_wall)`` receives a distorted, wall-clock-stamped
    ``(600, 800, 3)`` uint8 BGR frame. ``close()`` is optional (default no-op via the
    base-class fallback the export calls defensively)."""

    def push(self, camera_name: str, frame_bgr: np.ndarray, t_wall: float) -> None: ...


class CallbackSink:
    """Adapts a plain ``callable(camera_name, frame_bgr, t_wall)`` onto ``FrameSink``.

    The infra feeder wraps its enqueue function here (or subclasses ``FrameSink``
    directly). Keeps FrameExport ignorant of the transport."""

    def __init__(self, callback: Callable[[str, np.ndarray, float], None]):
        self._cb = callback

    def push(self, camera_name: str, frame_bgr: np.ndarray, t_wall: float) -> None:
        self._cb(camera_name, frame_bgr, t_wall)

    def close(self) -> None:  # no-op; the callback owns its own lifecycle
        pass


class LocalDirSink:
    """Debug sink: writes each frame as a JPEG under ``out_dir`` (BGR, cv2.imwrite).

    Filenames are ``<camera>_<seq>.jpg`` with a zero-padded per-camera sequence counter,
    so frames sort chronologically. Also records the wall-clock stamp of each write in
    ``self.stamps`` (per camera) for offline inspection. Not for the hot path — it does
    disk I/O per frame — but ideal for the ``--cameras-export`` debug flow and tests."""

    def __init__(self, out_dir: Path | str, *, jpeg_quality: int = 90):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._quality = int(jpeg_quality)
        self._counts: dict[str, int] = {}
        self.stamps: dict[str, list[float]] = {}

    def push(self, camera_name: str, frame_bgr: np.ndarray, t_wall: float) -> None:
        seq = self._counts.get(camera_name, 0)
        self._counts[camera_name] = seq + 1
        self.stamps.setdefault(camera_name, []).append(t_wall)
        path = self.out_dir / f"{camera_name}_{seq:05d}.jpg"
        cv2.imwrite(
            str(path), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self._quality]
        )

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------------------
# FrameExport config + service
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameExportConfig:
    """Config block for the camera export (wired from the CLI / config).

    ``rate_hz`` is the target per-camera export rate (default 30, independent of the
    display feeds). ``robot`` is which robot's cameras to export (default 0 — the primary
    robot). ``cameras`` selects which of the four to export (default all). ``jpeg_quality``
    is passed to sinks that JPEG-encode (LocalDirSink / the feeder)."""

    rate_hz: float = 30.0
    robot: int = 0
    cameras: tuple[str, ...] = ("front_left", "front_right", "rear_left", "rear_right")
    jpeg_quality: int = 90

    def resolved_cameras(self) -> tuple[str, ...]:
        """The configured cameras, validated against the known calibration set."""
        for cam in self.cameras:
            if cam not in CAMERA_CALIB:
                raise ValueError(
                    f"unknown camera {cam!r}; known: {sorted(CAMERA_CALIB)}"
                )
        return tuple(self.cameras)


def rgb_to_bgr(rgb: np.ndarray) -> np.ndarray:
    """MuJoCo renders RGB; the real ``cscore`` path is BGR (OpenCV). Convert + make
    C-contiguous (the FrameSink contract requires contiguous BGR)."""
    return np.ascontiguousarray(rgb[:, :, ::-1])


@dataclass
class FrameExport:
    """Renders + distorts + hands off the four cameras of one robot (perception_plan §2).

    Composition, NOT a fork of the GL plumbing: FrameExport owns a
    :class:`~pwrdrive.render.cameras.FeedRenderer` (the exact same offscreen camera
    infrastructure the display feeds use) and one :class:`Distorter` per camera. It runs
    as a :class:`~pwrdrive.render.pipeline.RenderWorker` over the render pipeline's
    ``SnapshotBus`` — it consumes the same immutable qpos snapshots the display feeds do,
    so it is observation-only: it never touches the physics loop, the live ``MjData``, or
    the sim RNG, and attaching it leaves the physics trajectory bit-identical (asserted in
    the determinism test).

    Lifecycle:
      * ``FrameExport(sim, sink, config=...)`` on the physics/main thread (light — no GL).
      * ``export.attach(pipeline)`` registers a paced worker on the pipeline's bus.
      * The worker thread builds its own ``FeedRenderer`` + private ``MjData`` (GL contexts
        are thread-bound), then per snapshot: renders each camera (pinhole RGB) → BGR →
        distort → ``sink.push(name, bgr, time.time())``.

    For headless / test use without the full pipeline, ``render_frame(cam, data)`` and
    ``process_snapshot(snap)`` are exposed directly (see the tests)."""

    sim: object
    sink: FrameSink
    config: FrameExportConfig = field(default_factory=FrameExportConfig)

    def __post_init__(self) -> None:
        self._cameras = self.config.resolved_cameras()
        self._distorters = {c: Distorter(CAMERA_CALIB[c]) for c in self._cameras}
        # Per-camera monotonic-clamp for the wall-clock stamp: time.time() can (rarely)
        # step backwards on NTP correction; the FrameSink contract promises non-decreasing
        # stamps per camera, so we clamp.
        self._last_stamp: dict[str, float] = {}
        self._lock = threading.Lock()
        self.frames_pushed = 0  # single-writer (the worker thread)
        # E2E kill-switch (visual-only): the worker applies this to ITS render model before
        # each frame. True by default; toggled via set_tags_visible().
        self._tags_visible = True

    @property
    def cameras(self) -> tuple[str, ...]:
        return self._cameras

    def distort(self, camera: str, pinhole_bgr: np.ndarray) -> np.ndarray:
        """Apply ``camera``'s real lens distortion to a pinhole BGR frame."""
        return self._distorters[camera].apply(pinhole_bgr)

    def set_tags_visible(self, visible: bool) -> None:
        """E2E kill-switch: hide/show the AprilTag panels in the EXPORTED frames.

        Visual-only (see :class:`TagVisibility`) — physics, determinism, and the sim state
        are untouched; the april-server simply stops/starts seeing tags. Thread-safe: the
        worker applies the flag to its render model before the next frame."""
        self._tags_visible = bool(visible)

    @property
    def tags_visible(self) -> bool:
        return self._tags_visible

    def _stamp(self, camera: str) -> float:
        """Wall-clock capture time, clamped non-decreasing per camera (contract)."""
        t = time.time()
        prev = self._last_stamp.get(camera)
        if prev is not None and t < prev:
            t = prev
        self._last_stamp[camera] = t
        return t

    def _emit(self, camera: str, pinhole_rgb: np.ndarray) -> None:
        """Convert → distort → stamp → push one camera's frame to the sink."""
        bgr = rgb_to_bgr(pinhole_rgb)
        distorted = self._distorters[camera].apply(bgr)
        t = self._stamp(camera)
        self.sink.push(camera, distorted, t)
        self.frames_pushed += 1

    # -- worker setup (composed with render/pipeline; runs INSIDE the worker thread) ----

    def _worker_setup(self, model):
        """A ``WorkerSetup`` for ``render.pipeline.RenderWorker`` — builds the GL-bound
        FeedRenderer + private MjData inside the worker thread and returns (render, close).
        Rendering only reads a snapshot's qpos into a private MjData (observation-only)."""
        import mujoco

        # Loaded before the worker starts: beside a running sim the import takes seconds.
        import pwrdrive.render.static_meshes  # noqa: F401
        from pwrdrive.render.cameras import FeedRenderer
        from pwrdrive.render.pipeline import sync_render_data

        def setup():
            data = mujoco.MjData(model)
            fr = FeedRenderer(self.sim, self.config.robot, model=model)
            tags = TagVisibility(model)

            def render(snap) -> None:
                tags.set(self._tags_visible)  # E2E kill-switch (visual-only, cheap no-op)
                sync_render_data(model, data, snap.qpos)
                for cam in self._cameras:
                    self._emit(cam, fr.render_from(data, cam))
                return None  # frames go to the sink, not a mailbox

            return render, fr.close

        return setup

    def attach(self, pipeline) -> object:
        """Register a paced export worker on ``pipeline``'s SnapshotBus and return it.

        Uses the pipeline's frozen, read-only model copy (the same one the display feed
        workers use) so the export never touches the live, runtime-mutated ``sim.model``.
        Call ``pipeline.start()`` (or start the returned worker) to begin; the worker
        paces itself to ``config.rate_hz`` independent of the display feed rate."""
        from pwrdrive.render.pipeline import RenderWorker

        worker = RenderWorker(
            pipeline.bus,
            self._worker_setup(pipeline._model),  # noqa: SLF001 (shared read-only model)
            target_fps=self.config.rate_hz,
            name="cameras-export",
        )
        return worker

    # -- direct (non-pipeline) helpers for headless / tests -----------------------------

    def render_frame(self, camera: str, feed_renderer, data=None) -> np.ndarray:
        """Render + distort ONE camera through an existing ``FeedRenderer`` (BGR uint8).

        ``data`` (optional) renders from an explicit MjData snapshot; else the renderer's
        live-sim path. Does not push to the sink — for tests / one-shot captures."""
        rgb = feed_renderer.render(camera) if data is None else feed_renderer.render_from(
            data, camera
        )
        return self._distorters[camera].apply(rgb_to_bgr(rgb))

    def process_snapshot(self, snap, feed_renderer, data, model) -> None:
        """Render every configured camera from a qpos ``snap`` and push to the sink.

        Mirrors what the worker does per snapshot, but callable directly (tests drive the
        rate/timestamp behavior through this without a live pipeline thread)."""
        from pwrdrive.render.pipeline import sync_render_data

        sync_render_data(model, data, snap.qpos)
        for cam in self._cameras:
            self._emit(cam, feed_renderer.render_from(data, cam))


def build_export(
    sim,
    sink: FrameSink,
    *,
    rate_hz: float = 30.0,
    robot: int = 0,
    cameras: Sequence[str] | None = None,
    jpeg_quality: int = 90,
) -> FrameExport:
    """Convenience constructor from loose kwargs (used by the CLI wiring)."""
    cfg = FrameExportConfig(
        rate_hz=rate_hz,
        robot=robot,
        cameras=tuple(cameras) if cameras is not None else FrameExportConfig().cameras,
        jpeg_quality=jpeg_quality,
    )
    return FrameExport(sim=sim, sink=sink, config=cfg)
