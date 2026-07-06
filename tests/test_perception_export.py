"""Perception frame-export fidelity tests (perception_plan.md §2, Wave C).

Covers:
  * distortion round-trip — a synthetic tag-rich pinhole frame, distorted by our LUT,
    then ``cv2.undistort``-ed with the team's K/dist, recovers the pinhole frame to
    subpixel RMS < 0.5 px in the central 80% (edge behavior reported);
  * rate control — the export honors its ~30 fps target and stamps frames with
    monotonically non-decreasing wall-clock times;
  * headless export — the full render→distort→handoff path runs under MUJOCO_GL like the
    other render tests (skips cleanly without the CAD mesh cache);
  * determinism — attaching the export leaves the physics trajectory BIT-identical
    (observation-only, the CRITICAL guarantee).
"""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

from pwrdrive.assets.meshes import DEFAULT_BUILD_DIR
from pwrdrive.perception.calibration import CALIB_RES, CAMERA_CALIB
from pwrdrive.perception.frame_export import (
    CallbackSink,
    Distorter,
    FrameExport,
    FrameExportConfig,
    LocalDirSink,
    build_distort_maps,
)

cv2 = pytest.importorskip("cv2")

_HAVE_MESHES = (DEFAULT_BUILD_DIR / "robot" / "manifest.json").exists() and (
    DEFAULT_BUILD_DIR / "field" / "manifest.json"
).exists()
_TAG_JSON = DEFAULT_BUILD_DIR.parent / "field" / "2026-rebuilt-welded.json"
_HAVE_SCENE = _HAVE_MESHES and _TAG_JSON.exists()


# --------------------------------------------------------------------------------------
# Distortion round-trip
# --------------------------------------------------------------------------------------


def test_analytic_model_matches_cv2_undistort():
    """Sanity: our forward Brown-Conrady projection is the exact model ``cv2.undistort``
    inverts. A grid of pinhole points, forward-distorted analytically then
    ``cv2.undistortPoints``-ed back, returns to itself to sub-thousandth-pixel. (This pins
    the *model*; the image-pipeline round-trip is the fidelity gate below.)"""
    w, h = CALIB_RES
    for name, c in CAMERA_CALIB.items():
        K, dist = c.K, c.dist
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        k1, k2, p1, p2, k3 = dist
        pts = np.array(
            [
                [px, py]
                for py in range(int(h * 0.1), int(h * 0.9), 30)
                for px in range(int(w * 0.1), int(w * 0.9), 30)
            ],
            np.float64,
        )
        xn = (pts[:, 0] - cx) / fx
        yn = (pts[:, 1] - cy) / fy
        r2 = xn * xn + yn * yn
        rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        xd = xn * rad + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
        yd = yn * rad + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
        dpix = np.stack([fx * xd + cx, fy * yd + cy], 1)
        back = cv2.undistortPoints(dpix.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
        rms = float(np.sqrt(np.mean(np.sum((back - pts) ** 2, axis=1))))
        assert rms < 1e-3, f"{name}: analytic model round-trip RMS {rms} px"


def _blob_grid(w: int, h: int, step: int = 60, r: int = 4):
    """A sparse grid of solid dots (sub-pixel-locatable blobs) on black, with the
    ground-truth centers. Blobs — not checkerboard corners — because a repetitive
    checkerboard defeats sub-pixel feature localization (aliasing / aperture problem)."""
    img = np.zeros((h, w), np.uint8)
    gt = []
    for py in range(step, h - step, step):
        for px in range(step, w - step, step):
            cv2.circle(img, (px, py), r, 255, -1)
            gt.append((px, py))
    return img, np.array(gt, np.float64)


def _centroid_errors(recovered: np.ndarray, gt: np.ndarray, half: int = 8):
    """Per-blob intensity-centroid displacement (px) of ``recovered`` vs ground-truth
    centers ``gt``. NaN for blobs that vanished (e.g. cropped at the edge)."""
    h, w = recovered.shape[:2]
    errs = []
    for gx, gy in gt:
        x0, x1 = int(gx - half), int(gx + half + 1)
        y0, y1 = int(gy - half), int(gy + half + 1)
        patch = recovered[y0:y1, x0:x1].astype(np.float64)
        if patch.sum() < 50:
            errs.append(np.nan)
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1]
        cx = (xs * patch).sum() / patch.sum()
        cy = (ys * patch).sum() / patch.sum()
        errs.append(float(np.hypot(cx - gx, cy - gy)))
    return np.array(errs)


def test_image_round_trip_subpixel_central_80pct():
    """THE fidelity gate: a tag-rich synthetic pinhole frame, distorted by our LUT
    (``cv2.remap``), then ``cv2.undistort``-ed with the team's K/dist, recovers the pinhole
    frame to sub-pixel accuracy in the central 80%. Measured by blob-centroid displacement;
    asserted < 0.5 px RMS. Edge behavior reported (not asserted — the frame edge samples the
    black border where the real camera sees a wider FOV)."""
    w, h = CALIB_RES
    board, gt = _blob_grid(w, h)
    worst_cen = 0.0
    for name, c in CAMERA_CALIB.items():
        d = Distorter(c)
        undist = cv2.undistort(d.apply(cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)), c.K, c.dist)
        recovered = cv2.cvtColor(undist, cv2.COLOR_BGR2GRAY)
        errs = _centroid_errors(recovered, gt)
        finite = np.isfinite(errs)
        central = (
            finite
            & (gt[:, 0] > w * 0.1)
            & (gt[:, 0] < w * 0.9)
            & (gt[:, 1] > h * 0.1)
            & (gt[:, 1] < h * 0.9)
        )
        edge = finite & ~central
        cen_rms = float(np.sqrt(np.mean(errs[central] ** 2)))
        cen_max = float(errs[central].max())
        edge_rms = float(np.sqrt(np.mean(errs[edge] ** 2))) if np.any(edge) else 0.0
        worst_cen = max(worst_cen, cen_rms)
        print(
            f"{name}: central-80% round-trip RMS {cen_rms:.4f} px (max {cen_max:.4f}), "
            f"edge RMS {edge_rms:.4f} px"
        )
        assert cen_rms < 0.5, f"{name}: central round-trip RMS {cen_rms:.4f} px >= 0.5"
    print(f"WORST central-80% round-trip RMS across all 4 cameras: {worst_cen:.4f} px")


def test_distort_maps_shape_and_dtype():
    for c in CAMERA_CALIB.values():
        mx, my = build_distort_maps(c)
        assert mx.shape == (c.height, c.width) and mx.dtype == np.float32
        assert my.shape == (c.height, c.width) and my.dtype == np.float32


# --------------------------------------------------------------------------------------
# Sinks + rate control + timestamps (no GL — uses a fake feed renderer)
# --------------------------------------------------------------------------------------


class _FakeSim:
    """Just enough for FrameExport construction (it never touches sim without a renderer)."""


class _FakeFeedRenderer:
    """Returns a deterministic pinhole RGB frame per camera (no GL) so the rate/timestamp
    behavior can be driven headlessly without the mesh cache."""

    def __init__(self):
        self.calls = 0

    def render(self, cam: str) -> np.ndarray:
        self.calls += 1
        img = np.zeros((CALIB_RES[1], CALIB_RES[0], 3), np.uint8)
        img[100:200, 100:200] = 200  # a bright patch so distortion is a real op
        return img


def test_callback_sink_receives_contract_shaped_frames():
    got: list[tuple] = []
    sink = CallbackSink(
        lambda n, f, t: got.append((n, f.shape, f.dtype, f.flags["C_CONTIGUOUS"], t))
    )
    exp = FrameExport(sim=_FakeSim(), sink=sink, config=FrameExportConfig())
    fr = _FakeFeedRenderer()
    for cam in exp.cameras:
        exp._emit(cam, fr.render(cam))
    assert len(got) == 4
    for name, shape, dtype, contig, t in got:
        assert name in CAMERA_CALIB
        assert shape == (600, 800, 3)
        assert dtype == np.uint8
        assert contig is True  # C-contiguous BGR per the FrameSink contract
        assert t > 0  # wall-clock stamp


def test_timestamps_monotonic_per_camera():
    stamps: dict[str, list[float]] = {}
    sink = CallbackSink(lambda n, f, t: stamps.setdefault(n, []).append(t))
    exp = FrameExport(sim=_FakeSim(), sink=sink, config=FrameExportConfig())
    fr = _FakeFeedRenderer()
    for _ in range(10):
        for cam in exp.cameras:
            exp._emit(cam, fr.render(cam))
    for cam, ts in stamps.items():
        assert ts == sorted(ts), f"{cam} timestamps not monotonic"


def test_rate_control_honors_target_fps():
    """Driven through a real RenderWorker over a SnapshotBus with a fake (no-GL) render
    function, the export renders ~30 fps from a much faster snapshot stream."""
    from pwrdrive.render.pipeline import RenderSnapshot, RenderWorker, SnapshotBus

    count = [0]
    sink = CallbackSink(lambda n, f, t: count.__setitem__(0, count[0] + 1))
    exp = FrameExport(sim=_FakeSim(), sink=sink, config=FrameExportConfig(rate_hz=30))
    fr = _FakeFeedRenderer()

    def setup():
        def render(snap):
            for cam in exp.cameras:
                exp._emit(cam, fr.render(cam))
            return None

        return render, None

    bus = SnapshotBus()
    w = RenderWorker(bus, setup, target_fps=30, name="export-test")
    w.start()
    try:
        end = time.perf_counter() + 1.0
        s = 0
        while time.perf_counter() < end:
            s += 1
            bus.publish(
                RenderSnapshot(
                    seq=s, tick=s, sim_time=s * 0.02, qpos=np.zeros(4), state=None
                )
            )
            time.sleep(0.002)  # ~500 Hz snapshot stream
    finally:
        bus.close()
        w.stop()
    assert w.error is None
    # ~30 render passes in ~1 s (each pass = 4 camera pushes). Generous CI bounds.
    passes = count[0] // 4
    assert 15 <= passes <= 45, f"{passes} export passes (want ~30)"


def test_local_dir_sink_writes_jpegs(tmp_path):
    sink = LocalDirSink(tmp_path, jpeg_quality=85)
    exp = FrameExport(sim=_FakeSim(), sink=sink, config=FrameExportConfig())
    fr = _FakeFeedRenderer()
    for cam in exp.cameras:
        exp._emit(cam, fr.render(cam))
    jpgs = sorted(tmp_path.glob("*.jpg"))
    assert len(jpgs) == 4
    # Each is a readable 800x600 image.
    for p in jpgs:
        img = cv2.imread(str(p))
        assert img.shape == (600, 800, 3)


def test_unknown_camera_rejected():
    with pytest.raises(ValueError, match="unknown camera"):
        FrameExport(sim=_FakeSim(), sink=CallbackSink(lambda *a: None),
                    config=FrameExportConfig(cameras=("front_left", "nope")))


# --------------------------------------------------------------------------------------
# Headless GL export (needs the CAD mesh cache) + determinism
# --------------------------------------------------------------------------------------


def _scene_sim():
    """A meshed, camera-configured Sim for robot0 (headless). Skips without the cache."""
    from pwrdrive.assets.scene import build_visual_assets
    from pwrdrive.config.models import Config, RenderConfig, RobotEntry
    from pwrdrive.core.sim import Sim

    visual = build_visual_assets(tag_json=_TAG_JSON)
    cfg = Config(
        seed=7,
        render=RenderConfig(meshes=True),
        robots=(RobotEntry(name="r0", start_pose=(3.0, 4.0, 0.0), cameras=True),),
    )
    sim = Sim(cfg, visual=visual)
    sim.reset(7)
    return sim, cfg


@pytest.mark.skipif(not _HAVE_SCENE, reason="converted mesh cache absent")
def test_headless_gl_export_runs():
    """The real render→distort→handoff path runs under MUJOCO_GL (like the render tests),
    producing distorted (600,800,3) BGR frames with tags visible (non-trivial content)."""
    os.environ.setdefault("MUJOCO_GL", os.environ.get("MUJOCO_GL", ""))
    from pwrdrive.render.cameras import FeedRenderer

    sim, _ = _scene_sim()
    frames: dict[str, np.ndarray] = {}
    sink = CallbackSink(lambda n, f, t: frames.__setitem__(n, f))
    exp = FrameExport(sim=sim, sink=sink, config=FrameExportConfig())
    fr = FeedRenderer(sim, 0)
    try:
        for cam in exp.cameras:
            exp._emit(cam, fr.render(cam))
    finally:
        fr.close()
    assert set(frames) == set(exp.cameras)
    for name, f in frames.items():
        assert f.shape == (600, 800, 3) and f.dtype == np.uint8
        assert f.std() > 5.0, f"{name} frame looks blank (std {f.std():.1f})"


@pytest.mark.skipif(not _HAVE_SCENE, reason="converted mesh cache absent")
def test_export_does_not_perturb_physics_bit_identical():
    """CRITICAL: attaching the export must be observation-only. Same seed + controls, one
    Sim bare and one with the export rendering+distorting+pushing every tick — the
    qpos/qvel trajectory and the RNG stream must be BIT-equal."""
    import mujoco

    from pwrdrive.core.sim import Controls
    from pwrdrive.render.cameras import FeedRenderer
    from pwrdrive.render.pipeline import sync_render_data

    def controls(t: int, n: int) -> Controls:
        c = Controls.zeros(n)
        for i in range(n):
            c.chassis[i, 0] = 2.0 * np.sin(0.05 * t + i)
            c.chassis[i, 1] = 1.0 * np.cos(0.04 * t + i)
            c.chassis[i, 2] = 0.7 * np.sin(0.03 * t)
            c.intake_active[i] = True
        return c

    ticks = 60

    # Run A: bare.
    sim_a, cfg = _scene_sim()
    sim_a.start_match()
    traj_a = []
    for t in range(ticks):
        sim_a.step(controls(t, cfg.num_robots))
        traj_a.append(sim_a._data.qpos.tobytes() + sim_a._data.qvel.tobytes())

    # Run B: identical sim, plus a full render+distort+push of every camera each tick,
    # reading qpos snapshots into a PRIVATE MjData (exactly the observation-only path).
    sim_b, cfg = _scene_sim()
    sim_b.start_match()
    model = sim_b.model
    fr = FeedRenderer(sim_b, 0, model=model)
    priv = mujoco.MjData(model)
    pushed = [0]
    sink = CallbackSink(lambda n, f, t: pushed.__setitem__(0, pushed[0] + 1))
    exp = FrameExport(sim=sim_b, sink=sink, config=FrameExportConfig())
    traj_b = []
    try:
        for t in range(ticks):
            sim_b.step(controls(t, cfg.num_robots))
            traj_b.append(sim_b._data.qpos.tobytes() + sim_b._data.qvel.tobytes())
            # Observation-only side effect: copy qpos into private data, render, distort, push.
            sync_render_data(model, priv, np.array(sim_b._data.qpos, copy=True))
            for cam in exp.cameras:
                exp._emit(cam, fr.render_from(priv, cam))
    finally:
        fr.close()

    assert pushed[0] == ticks * 4  # the export really ran
    assert traj_a == traj_b, "export perturbed the physics trajectory (NOT observation-only)"
    assert sim_a._rng.bit_generator.state == sim_b._rng.bit_generator.state
