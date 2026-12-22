"""E2 probe 4: pick robot0 pose by ANCHOR QUALITY (low anchor absrel, healthy
condition, gate ok), not just tag count. Occlusion needs a good clean baseline."""

from __future__ import annotations

import itertools
import math

import numpy as np

from pwrdrive.perception.depth import (
    DepthEstimator, StaticScene, anchors_from_apriltags, anchors_to_arrays,
    depth_metrics, fit_scale_shift, gate_frame, metric_from_relative, oracle_scale_shift,
)

CAM = "front_left"
PARK = [(i, 1.2 + 0.6 * i, 7.6, 0.0) for i in range(1, 6)]


def evalpose(scene, est, x, y, yaw):
    scene.place_robots(list(PARK) + [(0, x, y, yaw)])
    rec = scene.grab(CAM)
    try:
        tags = anchors_from_apriltags(rec.rgb, CAM)
    except AssertionError:
        return None
    n = len(tags) // 4
    if n < 2:
        return None
    pred = est.predict(rec.rgb)
    uv, dm = anchors_to_arrays(tags)
    al = fit_scale_shift(pred, uv, dm)
    v = gate_frame(pred, al, len(tags), rec.rgb)
    depth_m = metric_from_relative(pred, al.scale, al.shift) if al.ok else None
    aw = depth_metrics(depth_m, rec.depth_gt)["absrel"] if depth_m is not None else float("nan")
    os, ot = oracle_scale_shift(pred, rec.depth_gt)
    om = metric_from_relative(pred, os, ot)
    ow = depth_metrics(om, rec.depth_gt)["absrel"]
    # depth spread of the anchors themselves (m)
    spread = float(dm.max() - dm.min())
    return dict(x=x, y=y, yaw=round(yaw, 3), n=n, cond=round(al.condition, 4),
                anchor_absrel=round(aw, 3), oracle_absrel=round(ow, 3),
                gate=v.ok, anchor_z_spread_m=round(spread, 2))


def main():
    scene = StaticScene.build(config="configs/battleroom.toml")
    est = DepthEstimator()
    xs = [3.0, 4.5, 6.0, 8.25, 10.5, 13.0, 14.0]
    ys = [1.6, 2.5, 4.1, 5.7, 6.6]
    yaws = [k * math.pi / 6 for k in range(12)]
    rows = []
    for x, y, yaw in itertools.product(xs, ys, yaws):
        r = evalpose(scene, est, x, y, yaw)
        if r:
            rows.append(r)
    # rank: gate ok, then lowest anchor_absrel
    rows.sort(key=lambda r: (not r["gate"], r["anchor_absrel"]))
    print("best poses by anchor quality:")
    print(f"{'x':>5}{'y':>5}{'yaw':>7}{'n':>3}{'cond':>7}{'aAbsr':>7}{'oAbsr':>7}{'gate':>6}{'zspr':>6}")
    for r in rows[:20]:
        print(f"{r['x']:5.1f}{r['y']:5.1f}{r['yaw']:7.3f}{r['n']:3d}{r['cond']:7.3f}"
              f"{r['anchor_absrel']:7.3f}{r['oracle_absrel']:7.3f}{str(r['gate']):>6}"
              f"{r['anchor_z_spread_m']:6.2f}")
    scene.close()


if __name__ == "__main__":
    main()
