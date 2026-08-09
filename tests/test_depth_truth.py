"""Ground-truth RGB-D harness tests (depth-estimation research package).

Exercises :class:`pwrdrive.perception.depth.truth.TruthRenderer` and
:class:`pwrdrive.perception.depth.harness.StaticScene` against the real MuJoCo scene:
the metric z-depth convention, the pinhole floor geometry, sky/no-geometry -> inf, robot
occlusion (the seed of the occlusion experiments), and npz round-trip.

Needs the CAD build cache (``make assets``) for the mesh scene — skipped without it, like
the perception-loop determinism gate.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pwrdrive.assets.meshes import DEFAULT_BUILD_DIR

pytestmark = pytest.mark.skipif(
    not DEFAULT_BUILD_DIR.joinpath("robot", "manifest.json").exists(),
    reason="needs the CAD build cache (make assets)",
)

CAM = "front_left"
H, W = 600, 800


@pytest.fixture(scope="module")
def scene():
    """One default (single-robot) scene, reused across the read-only depth checks."""
    from pwrdrive.perception.depth.harness import StaticScene

    sc = StaticScene.build()
    yield sc
    sc.close()


def _front_left_geometry():
    """(mount_height_m, effective_fy_px) for the front_left pinhole render.

    The render uses a symmetric ``fovy`` derived from the intrinsic fy + 600px height, so
    the effective focal length is ``(H/2)/tan(fovy/2)`` and the principal point is the image
    center (row H/2). Mount height is the reconciled CAD plate z."""
    from pwrdrive.render.cameras import reconciled_mounts

    mt = reconciled_mounts()[CAM]
    fy = (H / 2.0) / math.tan(math.radians(mt.fovy_deg) / 2.0)
    return mt.z, fy


def test_depth_map_sane_ranges(scene):
    """Depth is finite in a majority of pixels and within physical bounds."""
    depth = scene.grab(CAM).depth_gt
    assert depth.shape == (H, W)
    assert depth.dtype == np.float32
    finite = np.isfinite(depth)
    assert finite.mean() > 0.5  # most of the frame sees field geometry
    vals = depth[finite]
    assert vals.min() > 0.05  # nothing implausibly close
    assert vals.max() < 60.0  # nothing beyond the field envelope


def test_floor_zdepth_matches_mount_trig(scene):
    """The floor at the bottom-center of the pinhole frame reads the z-depth predicted by
    the camera mount height + fovy: for a level camera at height ``h``, a pixel ``dv`` rows
    below the principal point looks down at ``alpha = atan(dv/fy)`` and hits the flat floor
    at z-depth ``h/tan(alpha)`` (z-depth, NOT ray length, per the verified convention)."""
    h, fy = _front_left_geometry()
    depth = scene.grab(CAM).depth_gt

    v = 595  # near the bottom edge, safely below the horizon
    alpha = math.atan((v - H / 2.0) / fy)
    expected = h / math.tan(alpha)

    strip = depth[v, W // 2 - 10 : W // 2 + 10]
    observed = float(np.median(strip[np.isfinite(strip)]))
    assert observed == pytest.approx(expected, rel=0.10), (
        f"floor z-depth {observed:.3f} != mount-trig {expected:.3f}"
    )


def test_sky_pixels_are_inf_and_above_the_floor(scene):
    """No-geometry (sky) pixels are inf and sit in the UPPER frame, while the bottom rows —
    which always see the floor — are essentially all finite. This ties depth=inf to the
    non-geometry background rather than to holes in the middle of solid geometry."""
    depth = scene.grab(CAM).depth_gt
    inf = ~np.isfinite(depth)
    assert inf.any(), "expected some sky/no-geometry pixels"

    rows = np.nonzero(inf)[0]
    assert rows.mean() < H / 2.0  # infinities live in the upper (sky) half

    bottom = np.isfinite(depth[H - 20 :, :])
    assert bottom.mean() > 0.95  # the floor fills the bottom of the frame


def test_place_robots_creates_occlusion():
    """A robot placed ~2m in front of robot0's front_left bearing collapses the central
    depth from the open-field baseline down to the robot body (~2m). This is the seed of
    the occlusion experiments."""
    from pwrdrive.perception.depth.harness import StaticScene
    from pwrdrive.render.cameras import reconciled_mounts

    mt = reconciled_mounts()[CAM]
    # robot0 near the blue wall, yawed so front_left (+45deg mount) looks straight down the
    # open +x length of the field.
    rx, ry, ryaw = 2.6, 6.0, math.radians(-45.0)
    # front_left camera world pose from the robot pose + mount offset.
    c, s = math.cos(ryaw), math.sin(ryaw)
    cam_x = rx + c * mt.x - s * mt.y
    cam_y = ry + s * mt.x + c * mt.y
    bearing = ryaw + mt.yaw  # world heading of the camera optical axis

    # A compact patch around the image center (the optical axis) — open field far away.
    patch = (slice(H // 2 - 50, H // 2 + 50), slice(W // 2 - 50, W // 2 + 50))

    sc = StaticScene.build(config="configs/battleroom.toml", place_robots=[(0, rx, ry, ryaw)])
    try:
        base = sc.grab(CAM).depth_gt[patch]
        base_min = float(base[np.isfinite(base)].min())
        assert base_min > 3.5, f"baseline central patch not open ({base_min:.2f} m)"

        tx = cam_x + 2.0 * math.cos(bearing)
        ty = cam_y + 2.0 * math.sin(bearing)
        sc.place_robots([(1, tx, ty, bearing + math.pi)])  # face back toward the camera
        occ = sc.grab(CAM).depth_gt[patch]
        occ_min = float(occ[np.isfinite(occ)].min())
        assert 1.0 < occ_min < 2.3, f"occluding robot z-depth {occ_min:.2f} not ~2 m"
        assert occ_min < base_min - 1.0  # a clear collapse toward the robot body
    finally:
        sc.close()


def test_npz_roundtrip(scene, tmp_path):
    """save_frames/load_frames preserve every field (rgb, depth incl. inf, pose, t, cam)."""
    from pwrdrive.perception.depth.harness import load_frames, save_frames

    records = [scene.grab(CAM), scene.grab("front_right")]
    path = tmp_path / "frames.npz"
    save_frames(path, records)
    loaded = load_frames(path)

    assert len(loaded) == len(records)
    for a, b in zip(records, loaded):
        assert a.cam == b.cam
        assert np.array_equal(a.rgb, b.rgb)
        assert np.array_equal(a.depth_gt, b.depth_gt)  # array_equal treats inf==inf
        assert a.robot_pose == pytest.approx(b.robot_pose)
        assert a.t == pytest.approx(b.t)
