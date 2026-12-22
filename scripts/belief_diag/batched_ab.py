"""Batched belief layer vs the scalar reference, on the same scene and the same metrics.

`jitter_report.py` is the definition of what the belief layer delivers; this runs its
statistics against `belief.batched` as well, so the batched rewrite can be accepted (or
rejected) on tracking accuracy rather than on throughput alone. Same wander, same fuel
layout, same warm-up, same match/ghost gates.

    uv run python scripts/belief_diag/batched_ab.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from jitter_report import DT, FIELD_L, FIELD_W, GATE, NEAR, _covered, _drive, _match  # noqa: E402

from pwrdrive.belief.batched import BatchedBeliefPipeline  # noqa: E402
from pwrdrive.belief.pipeline import BeliefPipeline  # noqa: E402
from pwrdrive.belief.types import TargetKind  # noqa: E402


def _scene(rng, n_robots, n_fuel):
    pose = np.zeros((n_robots, 3))
    pose[:, 0] = np.linspace(2.0, FIELD_L - 2.0, n_robots)
    pose[:, 1] = np.linspace(1.5, FIELD_W - 1.5, n_robots)
    vel = np.zeros((n_robots, 3))
    z = np.full(n_robots, 0.10)
    fuel = np.column_stack(
        [
            rng.uniform(0.5, FIELD_L - 0.5, n_fuel),
            rng.uniform(0.5, FIELD_W - 0.5, n_fuel),
            np.full(n_fuel, 0.075),
        ]
    )
    return pose, vel, z, fuel, np.ones(n_fuel, bool)


def _score(acc, ego_xy, pose, vel, ball_pos, ball_conf, ball_age, rob_pos, rob_age):
    d_ball = np.linalg.norm(pose[0][:2] - pose[0][:2])  # keep signature honest
    del d_ball
    fuel_xy = acc["_fuel"]
    near_ball = fuel_xy[np.linalg.norm(fuel_xy - ego_xy, axis=1) < NEAR]
    err, ghost = _match(ball_pos, fuel_xy, GATE)
    acc["b_err"].extend(err.tolist())
    acc["n_b"].append(ball_pos.shape[0])
    if ball_pos.shape[0]:
        acc["b_ghost"].append(float(ghost.mean()))
        acc["b_age"].extend(ball_age.tolist())
        acc["conf_ok"].extend(ball_conf[~ghost].tolist())
        acc["conf_ghost"].extend(ball_conf[ghost].tolist())
    if near_ball.size:
        acc["b_seen"].append(_covered(near_ball, ball_pos, GATE))

    other = pose[1:, :2]
    near_rob = other[np.linalg.norm(other - ego_xy, axis=1) < NEAR]
    rerr, rghost = _match(rob_pos, other, GATE + 0.4)
    acc["r_err"].extend(rerr.tolist())
    acc["n_r"].append(rob_pos.shape[0])
    if rob_pos.shape[0]:
        acc["r_ghost"].append(float(rghost.mean()))
        acc["r_age"].extend(rob_age.tolist())
    if near_rob.size:
        acc["r_seen"].append(_covered(near_rob, rob_pos, GATE + 0.4))


def _fresh(fuel_xy):
    acc = {
        k: []
        for k in (
            "b_err", "r_err", "b_age", "r_age", "b_seen", "r_seen",
            "b_ghost", "r_ghost", "conf_ok", "conf_ghost", "n_b", "n_r",
        )
    }
    acc["_fuel"] = fuel_xy
    return acc


def run_scalar(n_ticks, seed, n_robots, n_fuel):
    rng = np.random.default_rng(seed)
    pose, vel, z, fuel, in_play = _scene(rng, n_robots, n_fuel)
    pipe = BeliefPipeline(ego=0, field_length=FIELD_L, field_width=FIELD_W)
    pipe.reset(0.0)
    acc = _fresh(fuel[:, :2])
    t0 = time.perf_counter()
    for i in range(n_ticks):
        t = DT * i
        _drive(pose, vel, t)
        snap = pipe.step(t, DT, pose, z, fuel, in_play, rng)
        if i < 300:
            continue
        _score(acc, pose[0, :2], pose, vel, snap.ball_pos, snap.ball_conf, snap.ball_age,
               snap.robot_pos, snap.robot_age)
    acc["_wall"] = time.perf_counter() - t0
    return acc


def run_batched(n_ticks, seed, n_robots, n_fuel, worlds=1):
    rng = np.random.default_rng(seed)
    pose, vel, z, fuel, in_play = _scene(rng, n_robots, n_fuel)
    ego = np.zeros((worlds, 1), np.int64)
    pipe = BatchedBeliefPipeline(worlds, 1, ego, FIELD_L, FIELD_W)
    pipe.reset(0.0)
    acc = _fresh(fuel[:, :2])
    t0 = time.perf_counter()
    for i in range(n_ticks):
        t = DT * i
        _drive(pose, vel, t)
        b = pipe.step(
            t, DT,
            np.broadcast_to(pose, (worlds, n_robots, 3)),
            np.broadcast_to(z, (worlds, n_robots)),
            np.broadcast_to(fuel, (worlds, n_fuel, 3)),
            np.broadcast_to(in_play, (worlds, n_fuel)),
            rng,
        )
        if i < 300:
            continue
        live = b.alive[0, 0]
        is_ball = live & (b.kind[0, 0] == TargetKind.BALL)
        is_rob = live & (b.kind[0, 0] == TargetKind.ROBOT)
        _score(acc, pose[0, :2], pose, vel,
               b.pos[0, 0][is_ball], b.conf[0, 0][is_ball], b.age[0, 0][is_ball],
               b.pos[0, 0][is_rob], b.age[0, 0][is_rob])
    acc["_wall"] = time.perf_counter() - t0
    return acc


def _fmt(acc):
    def m(k, pct=False):
        v = acc[k]
        return float(np.mean(v)) * (100.0 if pct else 1.0) if v else float("nan")

    return {
        "ball seen% <3m": m("b_seen", True),
        "ball err m": m("b_err"),
        "ball age s": m("b_age"),
        "ball ghost%": m("b_ghost", True),
        "ball tracks": m("n_b"),
        "robot seen% <3m": m("r_seen", True),
        "robot err m": m("r_err"),
        "robot age s": m("r_age"),
        "robot ghost%": m("r_ghost", True),
        "robot tracks": m("n_r"),
        "conf ok": m("conf_ok"),
        "conf ghost": m("conf_ghost"),
    }


def main() -> None:
    ticks = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    a = _fmt(run_scalar(ticks, 0, 6, 504))
    b = _fmt(run_batched(ticks, 0, 6, 504))
    print(f"{'metric':<18}{'scalar':>10}{'batched':>10}{'delta':>10}")
    for k in a:
        d = b[k] - a[k]
        print(f"{k:<18}{a[k]:10.3f}{b[k]:10.3f}{d:+10.3f}")


if __name__ == "__main__":
    main()
