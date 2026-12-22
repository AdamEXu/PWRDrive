"""GPS-delocalized geometry anchoring (geometry_anchors.py) — the no-tags anchor source.

Validates the chain the team design calls for: estimated global pose + known static field
model -> predicted static z-depth -> dense metric anchors -> robust scale/shift fit, with
unknown dynamic objects (an occluding robot) rejected as outliers rather than corrupting
the fit, and tolerance to realistic pose-estimate error. Uses synthetic predictions built
from ground truth (known s, t) so anchoring quality is measured without the network.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pwrdrive.perception.depth.align import fit_scale_shift, metric_from_relative
from pwrdrive.perception.depth.anchors import anchors_to_arrays
from pwrdrive.perception.depth.geometry_anchors import FieldGeometryAnchorSource
from pwrdrive.perception.depth.harness import StaticScene
from pwrdrive.perception.depth.metrics import depth_metrics

# Known affine used to fabricate "network output" from ground truth:
# pred_inv = (1/gt - T) / S, so a perfect fit recovers exactly (S, T).
S_TRUE, T_TRUE = 0.5, 0.1


def synthetic_pred_inv(depth_gt: np.ndarray) -> np.ndarray:
    inv = np.where(np.isfinite(depth_gt), 1.0 / depth_gt, 0.0)
    return ((inv - T_TRUE) / S_TRUE).astype(np.float32)


def _far_park_x(sc: StaticScene) -> float:
    # Opposite end of the field from robot0 (battleroom spawns robot0 at x~14.1, not the
    # default-config x~2.4 — park relative to the ACTUAL spawn, not an assumed one).
    x0, _, _ = sc.robot_pose()
    return 2.0 if x0 > 8.25 else 14.5


@pytest.fixture(scope="module")
def scene() -> StaticScene:
    # Multi-robot config so an occluder robot exists; ALL other robots parked at the far
    # end of the field until a test places one.
    sc = StaticScene.build(config="configs/battleroom.toml")
    x_far = _far_park_x(sc)
    n = sc._sim.config.num_robots  # noqa: SLF001
    sc.place_robots([(i, x_far, 1.2 + 0.9 * i, 0.0) for i in range(1, n)])
    yield sc
    sc.close()


@pytest.fixture(scope="module")
def source(scene: StaticScene) -> FieldGeometryAnchorSource:
    src = FieldGeometryAnchorSource(scene._sim)  # noqa: SLF001 (test owns the fixture)
    yield src
    src.close()


def test_predicted_depth_matches_truth_on_static_structure(scene, source):
    """At the TRUE pose, predicted static depth agrees with ground truth except where
    dynamic bodies (fuel balls, other robots) sit — the median over the frame is robust
    to those and must land within centimeters."""
    rec = scene.grab("front_left")
    pred = source.predicted_depth(rec.robot_pose, "front_left")
    both = np.isfinite(rec.depth_gt) & np.isfinite(pred)
    assert both.mean() > 0.5
    diff = np.abs(pred[both] - rec.depth_gt[both])
    assert np.median(diff) < 0.05, f"median |pred-gt| = {np.median(diff):.3f} m"
    # And most static pixels agree tightly (balls/robots are a minority of the frame).
    assert (diff < 0.10).mean() > 0.6


def test_occluding_robot_is_rejected_as_outliers(scene, source):
    """A robot 1.5 m in front of the camera is UNKNOWN to the geometry prediction (real
    robots don't know opponents' poses). Anchors landing on it read 'wall behind' while
    the (synthetic) network sees the robot — the robust fit must reject them and still
    recover the true affine from the visible static majority."""
    x0, y0, yaw0 = scene.robot_pose()
    bearing = yaw0 + math.radians(45.0)  # front_left mount yaw
    scene.place_robots([(1, x0 + 1.5 * math.cos(bearing), y0 + 1.5 * math.sin(bearing), 0.0)])
    try:
        rec = scene.grab("front_left")
        pred_inv = synthetic_pred_inv(rec.depth_gt)
        anchors = source.anchors(rec.robot_pose, "front_left", n=200, rng=np.random.default_rng(1))
        assert len(anchors) >= 100
        uv, depth = anchors_to_arrays(anchors)
        res = fit_scale_shift(pred_inv, uv, depth, robust=True)
        assert res.ok, res.flags
        assert abs(res.scale - S_TRUE) / S_TRUE < 0.05
        assert abs(res.shift - T_TRUE) < 0.05
        # The fit noticed the occluder: a nontrivial chunk of anchors must be outliers.
        assert res.n_inliers < res.n_anchors
        # End to end: aligned depth is metrically right on the CLEAN (non-occluded) region.
        occluded = rec.depth_gt < 1.2  # the robot body; static scene has nothing this close
        m = depth_metrics(
            metric_from_relative(pred_inv, res.scale, res.shift), rec.depth_gt, mask=~occluded
        )
        assert m["absrel"] < 0.02, m
    finally:
        scene.place_robots([(1, _far_park_x(scene), 2.1, 0.0)])


def test_tolerates_realistic_pose_error(scene, source):
    """The 'GPS' pose is never exact (E2E baseline: p50 ~6 cm with tags, worse blind).
    Anchoring from a pose off by 10 cm / 3 deg must still recover scale within ~15% and
    keep aligned near-field error bounded — flat-surface anchors absorb small pose error;
    silhouette edges (excluded) are what would not."""
    rec = scene.grab("front_left")
    pred_inv = synthetic_pred_inv(rec.depth_gt)
    x, y, yaw = rec.robot_pose
    est_pose = (x + 0.10, y - 0.03, yaw + math.radians(3.0))
    anchors = source.anchors(est_pose, "front_left", n=200, rng=np.random.default_rng(2))
    assert len(anchors) >= 100
    uv, depth = anchors_to_arrays(anchors)
    res = fit_scale_shift(pred_inv, uv, depth, robust=True)
    assert res.ok, res.flags
    assert abs(res.scale - S_TRUE) / S_TRUE < 0.15
    m = depth_metrics(metric_from_relative(pred_inv, res.scale, res.shift), rec.depth_gt)
    assert m["absrel"] < 0.10, m


def test_anchors_need_no_tags(scene, source):
    """rear_left sees ZERO AprilTags at the default spawn (setup-phase survey) — the whole
    point of geometry anchoring is that it works anyway, with enough inverse-depth spread
    to make scale observable."""
    anchors = source.anchors(scene.robot_pose(), "rear_left", n=200, rng=np.random.default_rng(3))
    assert len(anchors) >= 100
    _, depth = anchors_to_arrays(anchors)
    assert float(np.std(1.0 / depth)) > 0.02  # spread in inverse depth => scale observable
