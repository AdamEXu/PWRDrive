"""A/B the perception stack under the old headlight and the fixed overhead rig.

    uv run python scripts/perception/lighting_ab.py tags
    uv run python scripts/perception/lighting_ab.py depth
    uv run python scripts/perception/lighting_ab.py contrast

``tags``      AprilTag detection against range: the robot backs away from tag 20 down a
              clear lane and the real pyapriltags detector runs on the rendered frame.
              Reports detection, decision margin and corner reprojection error per range.
``depth``     the monocular metric-depth pipeline over a spread of static poses, with
              both anchor sources, reporting AbsRel / delta1 / gate pass-rate.
``contrast``  what a tag's own pixels look like — black/white module luminance and
              Michelson contrast — with tag emission on and off, in the open and in
              shade. This is the evidence for whether emission=0.55 should stay.

The robot detector is A/B'd by the existing protocol instead of re-implemented here:
``uv run python scripts/perception/measure_detectors.py --lighting {headlight,overhead}``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

from pwrdrive.assets.scene import build_visual_assets
from pwrdrive.config.models import Config, Lighting, RenderConfig, RobotEntry
from pwrdrive.core.sim import Sim
from pwrdrive.perception.calibration import CALIB_RES, CAMERA_CALIB
from pwrdrive.perception.depth.anchors import _TAG_CORNER_SIGNS, DEFAULT_TAG_SIZE_M

REPO = Path(__file__).resolve().parents[2]
TAG_JSON = REPO / "assets" / "field" / "2026-rebuilt-welded.json"

MODES = ("headlight", "overhead")

# Tag 20 sits at (5.23, 4.03, 1.12) with its normal along +x, and the lane out to +x/+y
# from it is the longest unobstructed sight line on the field.
TAG_ID = 20
TAG_XY = (5.23, 4.03)
LANE_Y = 5.20


def _sim(mode: str, poses, *, shadows: bool = True) -> tuple[Sim, object]:
    lt = Lighting(mode=mode, shadows=shadows) if mode == "overhead" else Lighting(mode=mode)
    cfg = Config(
        seed=7,
        robots=tuple(
            RobotEntry(name=f"r{i}", start_pose=p, cameras=(i == 0)) for i, p in enumerate(poses)
        ),
        render=RenderConfig(
            meshes=True, width=CALIB_RES[0], height=CALIB_RES[1], lighting=lt
        ),
    )
    sim = Sim(cfg, visual=build_visual_assets(tag_json=TAG_JSON))
    return sim, sim.reset(7)


def _detector():
    from pyapriltags import Detector

    return Detector(families="tag36h11", nthreads=4, quad_decimate=1.0)


def _detect(rgb: np.ndarray, cam: str):
    import cv2

    calib = CAMERA_CALIB[cam]
    K = calib.K
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return _detector().detect(
        gray,
        estimate_tag_pose=True,
        camera_params=(float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])),
        tag_size=DEFAULT_TAG_SIZE_M,
    )


def _reproj_px(det, cam: str) -> float:
    K = CAMERA_CALIB[cam].K
    obj = np.hstack(
        [_TAG_CORNER_SIGNS * (DEFAULT_TAG_SIZE_M / 2.0), np.zeros((4, 1))]
    )
    cam_pts = (np.asarray(det.pose_R) @ obj.T).T + np.asarray(det.pose_t).reshape(3)
    uv = (K @ cam_pts.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    return float(np.linalg.norm(uv - np.asarray(det.corners), axis=1).max())


def tags() -> None:
    from pwrdrive.render.cameras import FeedRenderer, reconciled_mounts

    cam = "front_left"
    mount = reconciled_mounts()[cam]
    import pwrdrive.core.model as M

    cases = [("headlight", 0.55), ("overhead", 0.55), ("overhead", 0.0)]
    ranges = [1.5, 2.0, 3.0, 4.0, 5.0, 5.5, 6.0, 6.5, 8.0]
    print(f"tag {TAG_ID} at {TAG_XY}, robot on the y={LANE_Y} lane, tag centred in {cam}")
    print(f"{'range':>6} | " + " | ".join(f"{m + ' em=' + str(e):^30}" for m, e in cases))
    print(f"{'m':>6} | " + " | ".join(f"{'det margin  reproj px  luma':^30}" for _ in cases))
    for d in ranges:
        x = TAG_XY[0] + math.sqrt(max(d * d - (LANE_Y - TAG_XY[1]) ** 2, 0.01))
        # Point the mount (not the chassis) at the tag: the camera sits off-centre and
        # 45 deg off the chassis axis, so a chassis-aimed robot loses the tag by 4 m.
        yaw = math.atan2(TAG_XY[1] - LANE_Y, TAG_XY[0] - x) - mount.yaw
        cells = []
        for mode, em in cases:
            old, M._TAG_EMISSION = M._TAG_EMISSION, em
            try:
                sim, _ = _sim(mode, [(x, LANE_Y, yaw)])
                fr = FeedRenderer(sim, 0)
                try:
                    rgb = fr.render(cam)
                finally:
                    fr.close()
            finally:
                M._TAG_EMISSION = old
            hit = [t for t in _detect(rgb, cam) if t.tag_id == TAG_ID]
            f = rgb.astype(np.float64)
            luma = (0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]).mean()
            if hit:
                t = hit[0]
                cells.append(
                    f"{'Y':^4}{t.decision_margin:7.1f}{_reproj_px(t, cam):10.2f}{luma:8.1f} "
                )
            else:
                cells.append(f"{'.':^4}{'--':>7}{'--':>10}{luma:8.1f} ")
        print(f"{d:6.1f} | " + " | ".join(cells))


def _depth_poses() -> list[tuple[float, float, float]]:
    return [
        (8.0, 4.0, 0.0),
        (7.0, 2.0, 0.6),
        (9.5, 6.0, -2.4),
        (6.0, 5.5, 2.9),
        (12.0, 3.0, 1.4),
        (3.5, 4.5, 0.2),
    ]


def depth() -> None:
    from pwrdrive.perception.depth import DepthEstimator, run_frame
    from pwrdrive.perception.depth.geometry_anchors import FieldGeometryAnchorSource
    from pwrdrive.perception.depth.truth import TruthRenderer
    from pwrdrive.render.cameras import CAMERA_ORDER

    est = DepthEstimator()
    print(f"provider={est.active_provider}, {len(_depth_poses())} poses x 4 cameras")
    for mode in MODES:
        rows = {"apriltags": [], "geometry": [], "truth16": []}
        gates = {k: [0, 0] for k in rows}
        for pose in _depth_poses():
            sim, _ = _sim(mode, [pose])
            tr = TruthRenderer(sim, robot_index=0)
            geo = FieldGeometryAnchorSource(sim, robot_index=0)
            try:
                for cam in CAMERA_ORDER:
                    rgb, gt = tr.render_rgbd(cam)
                    for src in rows:
                        kw = (
                            {"est_pose": pose, "geometry_source": geo}
                            if src == "geometry"
                            else {}
                        )
                        try:
                            r = run_frame(rgb, cam, est, anchor_source=src, depth_gt=gt, **kw)
                        except Exception:
                            gates[src][1] += 1
                            continue
                        gates[src][1] += 1
                        if r.verdict.ok:
                            gates[src][0] += 1
                        if np.isfinite(r.metrics.get("absrel", np.nan)):
                            rows[src].append(
                                (r.metrics["absrel"], r.metrics["delta1"],
                                 r.metrics.get("oracle_absrel", np.nan))
                            )
            finally:
                tr.close()
        print(f"\n  {mode}:")
        for src, vals in rows.items():
            if not vals:
                print(f"    {src:<10} no usable fit")
                continue
            a = np.array(vals)
            ok, n = gates[src]
            print(
                f"    {src:<10} absrel p50 {np.median(a[:, 0]):.3f} p90 "
                f"{np.percentile(a[:, 0], 90):.3f}   delta1 p50 {np.median(a[:, 1]):.3f}"
                f"   oracle absrel p50 {np.nanmedian(a[:, 2]):.3f}   gate {ok}/{n}"
            )


def contrast() -> None:
    """Black/white module luminance on a tag panel, with emission on and off.

    A tag is read by thresholding its own black and white modules, so what matters is
    their separation. Michelson contrast (W-B)/(W+B) is that separation, normalised.
    The interesting cell is a SHADED tag: an emissive tag cannot be shaded at all.
    """
    import cv2

    from pwrdrive.render.cameras import FeedRenderer, reconciled_mounts

    cam = "front_left"
    d = 2.5
    x = TAG_XY[0] + math.sqrt(d * d - (LANE_Y - TAG_XY[1]) ** 2)
    yaw = math.atan2(TAG_XY[1] - LANE_Y, TAG_XY[0] - x) - reconciled_mounts()[cam].yaw
    hdr = f"{'lighting':<24}{'emission':>9}{'black':>7}{'white':>7}{'michelson':>11}{'det':>5}"
    print(hdr)
    for mode in MODES:
        for em in (0.55, 0.0):
            import pwrdrive.core.model as M

            old = M._TAG_EMISSION
            M._TAG_EMISSION = em
            try:
                sim, _ = _sim(mode, [(x, LANE_Y, yaw)])
                fr = FeedRenderer(sim, 0)
                try:
                    rgb = fr.render(cam)
                finally:
                    fr.close()
            finally:
                M._TAG_EMISSION = old
            hit = [t for t in _detect(rgb, cam) if t.tag_id == TAG_ID]
            if not hit:
                print(f"{mode:<26} {em:>9.2f} {'--':>7} {'--':>7} {'--':>10} {'.':>5}")
                continue
            t = hit[0]
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
            # Shrink to 78% of the detected quad: the corners sit on the black frame's
            # outer edge, so the full quad drags the white panel border in and pins every
            # Michelson reading at 1.0. Split the interior at its own median — a tag is
            # roughly half black modules and half white by construction.
            c = np.asarray(t.corners)
            inner = (c.mean(axis=0) + (c - c.mean(axis=0)) * 0.78).astype(np.int32)
            mask = np.zeros(gray.shape, np.uint8)
            cv2.fillPoly(mask, [inner], 1)
            px = gray[mask.astype(bool)]
            lo = px[px <= np.median(px)].mean()
            hi = px[px > np.median(px)].mean()
            print(
                f"{mode:<26} {em:>9.2f} {lo:>7.1f} {hi:>7.1f} "
                f"{(hi - lo) / max(hi + lo, 1e-6):>10.3f} {t.decision_margin:>5.0f}"
            )


if __name__ == "__main__":
    {"tags": tags, "depth": depth, "contrast": contrast}[sys.argv[1]]()
