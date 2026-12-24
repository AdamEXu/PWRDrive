"""Dump a belief-vs-truth replay as compact JSON for the HTML viewer.

Everything is quantised to integers (cm, degrees, percent) because the viewer only needs
enough precision to draw, and a float dump of 450 frames x ~50 tracks is several MB.

    uv run python scripts/belief_diag/export_replay.py > /tmp/replay.json
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from pwrdrive.belief.pipeline import BeliefPipeline
from pwrdrive.belief.sensor import (
    CameraSensorModel,
    default_mounts,
    optimal4_mounts,
    proposed_mounts,
)

FIELD_L, FIELD_W = 16.54, 8.02
DT = 0.02
STRIDE = 5  # emit every 5th tick -> 10 Hz playback
N_FRAMES = 450
N_FUEL = 504
N_ROBOTS = 6
GATE = 0.5  # ghost radius, m


def _drive(pose: np.ndarray, vel: np.ndarray, t: float) -> None:
    for i in range(pose.shape[0]):
        w = 0.22 + 0.06 * i
        vel[i, 0] = 2.2 * np.cos(w * t + 1.3 * i)
        vel[i, 1] = 1.7 * np.sin(0.75 * w * t + 2.1 * i)
        pose[i, 0] = np.clip(pose[i, 0] + vel[i, 0] * DT, 0.7, FIELD_L - 0.7)
        pose[i, 1] = np.clip(pose[i, 1] + vel[i, 1] * DT, 0.7, FIELD_W - 0.7)
        pose[i, 2] = math.atan2(vel[i, 1], vel[i, 0])


def _coverage(mounts, r: float = 1.5, n: int = 720) -> float:
    """Fraction of azimuth in some frustum at range r, ball height, parallax included."""
    az = np.linspace(-np.pi, np.pi, n, endpoint=False)
    tx, ty = r * np.cos(az), r * np.sin(az)
    seen = np.zeros(n, dtype=bool)
    for m in mounts:
        dx, dy = tx - m.x, ty - m.y
        cy, sy = math.cos(m.yaw), math.sin(m.yaw)
        fwd = dx * cy + dy * sy
        lat = -dx * sy + dy * cy
        rh = np.hypot(fwd, lat)
        elev = np.arctan2(0.075 - ((0.10 - 0.25) + m.z), np.maximum(rh, 1e-6))
        seen |= (
            (fwd > 0)
            & (np.abs(np.arctan2(lat, fwd)) < m.hfov / 2)
            & (np.abs(elev + m.pitch) < m.vfov / 2)
        )
    return round(float(seen.mean()) * 100, 1)


def build(mounts) -> dict:
    """One replay under a given camera layout. Same seed and same robot trajectories, so
    two layouts differ only in what the cameras could see."""
    rng = np.random.default_rng(7)
    pipe = BeliefPipeline(ego=0, field_length=FIELD_L, field_width=FIELD_W)
    pipe.sensor = CameraSensorModel(ego=0, config=pipe.sensor_config, mounts=mounts)
    pipe.reset(0.0)

    pose = np.zeros((N_ROBOTS, 3))
    pose[:, 0] = np.linspace(2.5, FIELD_L - 2.5, N_ROBOTS)
    pose[:, 1] = np.linspace(1.6, FIELD_W - 1.6, N_ROBOTS)
    vel = np.zeros((N_ROBOTS, 3))
    z = np.full(N_ROBOTS, 0.10)
    fuel = np.column_stack(
        [
            rng.uniform(0.5, FIELD_L - 0.5, N_FUEL),
            rng.uniform(0.5, FIELD_W - 0.5, N_FUEL),
            np.full(N_FUEL, 0.075),
        ]
    )
    in_play = np.ones(N_FUEL, bool)
    truth_xy = fuel[:, :2]

    frames = []
    recall = []          # fraction of fuel within 1.5 m that has a live track
    opp_recall = []
    tick = 0
    while len(frames) < N_FRAMES:
        t = DT * tick
        _drive(pose, vel, t)
        snap = pipe.step(t, DT, pose, z, fuel, in_play, rng)
        tick += 1
        if tick < 400 or tick % STRIDE:
            continue  # let the filter spin up, then decimate

        def pack(pos, conf, age, truth):
            """-> flat [x_cm, y_cm, conf_pct, age_ds, ghost] per track."""
            out = []
            if pos.shape[0]:
                if truth.shape[0]:
                    d = np.linalg.norm(pos[:, None, :] - truth[None, :, :], axis=2).min(axis=1)
                else:
                    d = np.full(pos.shape[0], 1e9)
                for k in range(pos.shape[0]):
                    out += [
                        int(round(pos[k, 0] * 100)),
                        int(round(pos[k, 1] * 100)),
                        int(round(float(conf[k]) * 100)),
                        int(round(min(float(age[k]), 25.0) * 10)),
                        int(d[k] > GATE),
                    ]
            return out

        near = truth_xy[np.linalg.norm(truth_xy - pose[0, :2], axis=1) < 1.5]
        if near.shape[0]:
            if snap.ball_pos.shape[0]:
                d = np.linalg.norm(near[:, None, :] - snap.ball_pos[None, :, :], axis=2)
                recall.append(float((d.min(axis=1) <= GATE).mean()))
            else:
                recall.append(0.0)
        if snap.robot_pos.shape[0]:
            d = np.linalg.norm(pose[1:, :2][:, None, :] - snap.robot_pos[None, :, :], axis=2)
            opp_recall.append(float((d.min(axis=1) <= 0.9).mean()))
        else:
            opp_recall.append(0.0)

        frames.append(
            {
                "e": [int(round(pose[0, 0] * 100)), int(round(pose[0, 1] * 100)),
                      int(round(math.degrees(pose[0, 2])))],
                "r": [v for i in range(1, N_ROBOTS) for v in
                      (int(round(pose[i, 0] * 100)), int(round(pose[i, 1] * 100)),
                       int(round(math.degrees(pose[i, 2]))))],
                "tb": pack(snap.ball_pos, snap.ball_conf, snap.ball_age, truth_xy),
                "tr": pack(snap.robot_pos, snap.robot_conf, snap.robot_age, pose[1:, :2]),
            }
        )

    return {
        "coverage": _coverage(mounts),
        "recall": round(float(np.mean(recall)) * 100, 1),
        "opp_recall": round(float(np.mean(opp_recall)) * 100, 1),
        "mounts": [
            {"x": round(m.x, 4), "y": round(m.y, 4),
             "yaw": round(math.degrees(m.yaw), 2), "hfov": round(math.degrees(m.hfov), 2)}
            for m in mounts
        ],
        "fuel": [int(round(v * 100)) for xy in truth_xy for v in xy],
        "frames": frames,
    }


def main() -> None:
    cur = build(default_mounts())
    prop = build(proposed_mounts(5))
    opt4 = build(optimal4_mounts())
    doc = {
        "field": [FIELD_L, FIELD_W],
        "hz": 1.0 / (DT * STRIDE),
        "max_range": 6.0,
        "layouts": [
            {"id": "current", "label": "Current — 4 × OV2311 (82.6° H)", "cams": 4, **cur},
            {"id": "proposed", "label": "Proposed — 5 × B0610 (98° H)", "cams": 5, **prop},
            {"id": "optimal4", "label": "Best 4-cam — 4 × B0610 (98° H)", "cams": 4, **opt4},
        ],
    }
    json.dump(doc, sys.stdout, separators=(",", ":"))


if __name__ == "__main__":
    main()
