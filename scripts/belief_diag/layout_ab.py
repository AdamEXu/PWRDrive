"""A/B recall of candidate camera layouts through the full belief pipeline.

Same wander-world as jitter_report, but the metric is the one that decides layouts:
recall of fuel within 1.5 m and of opponents within 3 m (coverage alone rewards
closing far arcs that never turn into tracks). Mount z here is the sim convention
(camera height above carpet = z - 0.15); layouts are specified by physical height.

    uv run python scripts/belief_diag/layout_ab.py [--ticks N] [--seeds N]
"""

from __future__ import annotations

import argparse

import numpy as np
from jitter_report import _covered, _drive  # noqa: E402  (same directory)

from pwrdrive.belief.pipeline import BeliefPipeline
from pwrdrive.belief.sensor import CameraSensorModel, make_mount

FIELD_L, FIELD_W = 16.54, 8.02
DT = 0.02
GATE = 0.5

# (x, y, h_above_carpet, yaw_deg, pitch_deg). B0610 = Arducam AR0234 USB3 wide,
# 110d/98h/75v spec; modelled 98x70. B0495 = 98d/85h/69v spec; modelled 85x60.
_B0610 = dict(hfov_deg=98.0, vfov_deg=70.0)
_B0495 = dict(hfov_deg=85.0, vfov_deg=60.0)
_OV2311 = dict(hfov_deg=82.6, vfov_deg=66.8)

LAYOUTS: dict[str, list] = {
    # As-built today (config x/y/yaw; z from the corrected CAD plate assignment:
    # front_right has no CAD plate, structure there tops out ~0.33).
    "current4_OV2311": [
        make_mount(0.0813, 0.324, 0.583 + 0.15, 45.0, 0.0, **_OV2311),
        make_mount(0.136, -0.324, 0.330 + 0.15, -52.904, 0.0, **_OV2311),
        make_mount(-0.0813, 0.324, 0.564 + 0.15, 135.0, 0.0, **_OV2311),
        make_mount(-0.297, -0.297, 0.342 + 0.15, -135.0, 0.0, **_OV2311),
    ],
    # Aims below are from the occluder-aware search (deployed intake + climber AABBs;
    # /tmp exploration scripts, 2026-08-02). Yaw seams verified <= HFOV.
    "B0610_4cam": [
        make_mount(0.06, 0.31, 0.70 + 0.15, 23.5, 15.0, **_B0610),
        make_mount(0.0, 0.335, 0.62 + 0.15, 145.0, 15.0, **_B0610),
        make_mount(0.0, -0.335, 0.42 + 0.15, -50.0, 10.0, **_B0610),
        make_mount(-0.34, -0.26, 0.38 + 0.15, -135.0, 10.0, **_B0610),
    ],
    "B0610_5cam": [
        make_mount(0.06, 0.31, 0.70 + 0.15, -9.0, 15.0, **_B0610),
        make_mount(-0.08, 0.31, 0.62 + 0.15, 146.5, 15.0, **_B0610),
        make_mount(0.0, -0.335, 0.42 + 0.15, -50.0, 10.0, **_B0610),
        make_mount(-0.33, 0.31, 0.45 + 0.15, 75.0, 10.0, **_B0610),
        make_mount(-0.34, -0.26, 0.38 + 0.15, -132.4, 10.0, **_B0610),
    ],
    "B0610_6cam": [
        make_mount(-0.08, 0.31, 0.62 + 0.15, 154.0, 15.0, **_B0610),
        make_mount(0.0, 0.335, 0.62 + 0.15, 30.0, 15.0, **_B0610),
        make_mount(0.31, 0.31, 0.47 + 0.15, 105.0, 10.0, **_B0610),
        make_mount(0.31, -0.31, 0.35 + 0.15, -105.0, 10.0, **_B0610),
        make_mount(0.0, -0.335, 0.42 + 0.15, -47.5, 10.0, **_B0610),
        make_mount(-0.33, -0.31, 0.38 + 0.15, -160.0, 10.0, **_B0610),
    ],
    "B0495_5cam": [
        make_mount(0.06, 0.31, 0.70 + 0.15, 8.5, 15.0, **_B0495),
        make_mount(-0.08, 0.31, 0.62 + 0.15, 159.0, 15.0, **_B0495),
        make_mount(0.0, -0.335, 0.42 + 0.15, -47.5, 10.0, **_B0495),
        make_mount(-0.33, 0.31, 0.45 + 0.15, 75.0, 10.0, **_B0495),
        make_mount(-0.34, 0.26, 0.45 + 0.15, 230.0, 10.0, **_B0495),
    ],
}


def run(mounts, n_ticks: int, seed: int, n_robots: int = 6, n_fuel: int = 504):
    rng = np.random.default_rng(seed)
    pipe = BeliefPipeline(ego=0, field_length=FIELD_L, field_width=FIELD_W)
    pipe.sensor = CameraSensorModel(ego=0, config=pipe.sensor_config, mounts=mounts)
    pipe.reset(0.0)

    pose = np.zeros((n_robots, 3))
    pose[:, 0] = np.linspace(2.0, FIELD_L - 2.0, n_robots)
    pose[:, 1] = np.linspace(1.5, FIELD_W - 1.5, n_robots)
    vel = np.zeros((n_robots, 3))
    z = np.full(n_robots, 0.10)
    fuel = np.column_stack([
        rng.uniform(0.5, FIELD_L - 0.5, n_fuel),
        rng.uniform(0.5, FIELD_W - 0.5, n_fuel),
        np.full(n_fuel, 0.075),
    ])
    in_play = np.ones(n_fuel, bool)

    b15, b30, r30, bghost = [], [], [], []
    for i in range(n_ticks):
        t = DT * i
        _drive(pose, vel, t)
        snap = pipe.step(t, DT, pose, z, fuel, in_play, rng)
        if i < 300:
            continue
        ego = pose[0, :2]
        d = np.linalg.norm(fuel[:, :2] - ego, axis=1)
        for radius, acc in ((1.5, b15), (3.0, b30)):
            near = fuel[d < radius][:, :2]
            if near.size:
                acc.append(_covered(near, snap.ball_pos, GATE))
        other = pose[1:, :2]
        near_r = other[np.linalg.norm(other - ego, axis=1) < 3.0]
        if near_r.size:
            r30.append(_covered(near_r, snap.robot_pos, GATE + 0.4))
        if snap.ball_pos.shape[0]:
            dg = np.linalg.norm(snap.ball_pos[:, None, :] - fuel[None, :, :2], axis=2)
            bghost.append(float((dg.min(axis=1) > GATE).mean()))
    return [float(np.mean(a)) if a else 0.0 for a in (b15, b30, r30, bghost)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    print(f"{'layout':<18}{'fuel<1.5m':>11}{'fuel<3m':>9}{'robot<3m':>10}{'ghost':>7}")
    for name, mounts in LAYOUTS.items():
        rows = np.array([run(mounts, args.ticks, s) for s in range(args.seeds)])
        m, sd = rows.mean(axis=0), rows.std(axis=0)
        print(f"{name:<18}{m[0]*100:9.1f}%±{sd[0]*100:3.1f}{m[1]*100:7.1f}%"
              f"{m[2]*100:8.1f}%{m[3]*100:6.1f}%")


if __name__ == "__main__":
    main()
