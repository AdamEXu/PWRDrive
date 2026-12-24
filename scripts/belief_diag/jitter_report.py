"""What the belief layer actually hands the policy, measured against ground truth.

This is the calibration target for the fast 2D env: every number here is a property the
2D approximation has to reproduce, and a regression in any of them means the policy is
training against a world that is easier (or harder) than the real robot's.

Reported per target kind:

  seen%       fraction of ticks a ground-truth target within `near` m has ANY live track
  err         position error of matched tracks (m) — the jitter
  vel err     velocity error on robot tracks (m/s), which is what extrapolation rides on
  age         seconds since the track was last actually measured (staleness)
  ghost%      confirmed tracks with no ground-truth target within `gate` m
  conf calib  mean confidence of correct tracks vs ghosts; these must separate

    uv run python scripts/belief_diag/jitter_report.py
"""

from __future__ import annotations

import numpy as np

from pwrdrive.belief.pipeline import BeliefPipeline

FIELD_L, FIELD_W = 16.54, 8.02
DT = 0.02
NEAR = 3.0  # "should have seen it" radius
GATE = 0.5  # ghost test radius


def _drive(pose: np.ndarray, vel: np.ndarray, t: float) -> None:
    """Lissajous wander for every robot, kept inside the field."""
    for i in range(pose.shape[0]):
        w = 0.25 + 0.07 * i
        vel[i, 0] = 2.0 * np.cos(w * t + i)
        vel[i, 1] = 1.6 * np.sin(0.8 * w * t + 2 * i)
        pose[i, 0] = np.clip(pose[i, 0] + vel[i, 0] * DT, 0.6, FIELD_L - 0.6)
        pose[i, 1] = np.clip(pose[i, 1] + vel[i, 1] * DT, 0.6, FIELD_W - 0.6)
        pose[i, 2] = np.arctan2(vel[i, 1], vel[i, 0])


def _match(track_xy: np.ndarray, truth_xy: np.ndarray, gate: float):
    """Greedy nearest-truth match. -> (err per matched track, ghost mask)."""
    if track_xy.shape[0] == 0:
        return np.zeros(0), np.zeros(0, bool)
    if truth_xy.shape[0] == 0:
        return np.zeros(0), np.ones(track_xy.shape[0], bool)
    d = np.linalg.norm(track_xy[:, None, :] - truth_xy[None, :, :], axis=2)
    nearest = d.min(axis=1)
    return nearest[nearest <= gate], nearest > gate


def run(n_ticks: int = 6000, seed: int = 0, n_robots: int = 6, n_fuel: int = 504):
    rng = np.random.default_rng(seed)
    pipe = BeliefPipeline(ego=0, field_length=FIELD_L, field_width=FIELD_W)
    pipe.reset(0.0)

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
    in_play = np.ones(n_fuel, bool)

    acc: dict[str, list] = {k: [] for k in
                            ("b_err", "r_err", "r_verr", "b_age", "r_age",
                             "b_seen", "r_seen", "b_ghost", "r_ghost",
                             "conf_ok", "conf_ghost", "n_b", "n_r")}

    for i in range(n_ticks):
        t = DT * i
        _drive(pose, vel, t)
        snap = pipe.step(t, DT, pose, z, fuel, in_play, rng)
        if i < 300:
            continue  # let the filter spin up

        ego_xy = pose[0, :2]
        # --- fuel ---
        d_ball = np.linalg.norm(fuel[:, :2] - ego_xy, axis=1)
        near_ball = fuel[d_ball < NEAR][:, :2]
        # Ghost test is against ALL fuel: a track on a ball 4 m out is correct, not a ghost.
        # NEAR only bounds the recall question ("should it have seen this one").
        err, ghost = _match(snap.ball_pos, fuel[:, :2], GATE)
        acc["b_err"].extend(err.tolist())
        acc["n_b"].append(snap.ball_pos.shape[0])
        if snap.ball_pos.shape[0]:
            acc["b_ghost"].append(float(ghost.mean()))
            acc["b_age"].extend(snap.ball_age.tolist())
            acc["conf_ok"].extend(snap.ball_conf[~ghost].tolist())
            acc["conf_ghost"].extend(snap.ball_conf[ghost].tolist())
        if near_ball.size:
            cov = _covered(near_ball, snap.ball_pos, GATE)
            acc["b_seen"].append(cov)

        # --- robots ---
        other = pose[1:, :2]
        d_rob = np.linalg.norm(other - ego_xy, axis=1)
        near_rob = other[d_rob < NEAR]
        rerr, rghost = _match(snap.robot_pos, other, GATE + 0.4)
        acc["r_err"].extend(rerr.tolist())
        acc["n_r"].append(snap.robot_pos.shape[0])
        if snap.robot_pos.shape[0]:
            acc["r_ghost"].append(float(rghost.mean()))
            acc["r_age"].extend(snap.robot_age.tolist())
            acc["r_verr"].extend(_vel_err(snap, other, vel[1:, :2]).tolist())
        if near_rob.size:
            acc["r_seen"].append(_covered(near_rob, snap.robot_pos, GATE + 0.4))

    return acc


def _covered(truth_xy: np.ndarray, track_xy: np.ndarray, gate: float) -> float:
    if track_xy.shape[0] == 0:
        return 0.0
    d = np.linalg.norm(truth_xy[:, None, :] - track_xy[None, :, :], axis=2)
    return float((d.min(axis=1) <= gate).mean())


def _vel_err(snap, truth_xy: np.ndarray, truth_v: np.ndarray) -> np.ndarray:
    if snap.robot_pos.shape[0] == 0 or truth_xy.shape[0] == 0:
        return np.zeros(0)
    d = np.linalg.norm(snap.robot_pos[:, None, :] - truth_xy[None, :, :], axis=2)
    j = d.argmin(axis=1)
    ok = d.min(axis=1) <= 0.9
    if not ok.any():
        return np.zeros(0)
    return np.linalg.norm(snap.robot_vel[ok] - truth_v[j[ok]], axis=1)


def _q(v, qs=(50, 90)):
    if not len(v):
        return "    n/a"
    a = np.asarray(v, dtype=float)
    return "  ".join(f"p{q}={np.percentile(a, q):.3f}" for q in qs)


def main() -> None:
    a = run()
    print(f"\nbelief vs ground truth   ({NEAR:.1f} m recall radius, "
          f"{GATE:.2f} m match gate)\n")
    print(f"  live tracks        fuel {np.mean(a['n_b']):5.1f}      "
          f"robots {np.mean(a['n_r']):4.2f}")
    print(f"  seen%              fuel {np.mean(a['b_seen'])*100:5.1f}%     "
          f"robots {(np.mean(a['r_seen'])*100 if a['r_seen'] else 0):5.1f}%")
    print(f"  ghost%             fuel {np.mean(a['b_ghost'])*100:5.1f}%     "
          f"robots {(np.mean(a['r_ghost'])*100 if a['r_ghost'] else 0):5.1f}%")
    print(f"\n  fuel  pos err (m)  {_q(a['b_err'])}")
    print(f"  fuel  age     (s)  {_q(a['b_age'])}")
    print(f"  robot pos err (m)  {_q(a['r_err'])}")
    print(f"  robot vel err (m/s){_q(a['r_verr'])}")
    print(f"  robot age     (s)  {_q(a['r_age'])}")
    co, cg = np.mean(a["conf_ok"] or [0]), np.mean(a["conf_ghost"] or [0])
    print(f"\n  confidence         real {co:.3f}   ghost {cg:.3f}   separation {co - cg:+.3f}")


if __name__ == "__main__":
    main()
