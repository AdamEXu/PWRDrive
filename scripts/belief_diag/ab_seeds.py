"""Two batched belief implementations, same statistics, many seeds.

`batched_ab.py` compares one seed against the scalar layer, which is the right test for
"does the batched layer track like the reference". It is the WRONG test for "did an
optimisation change behaviour": any change that shifts how much RNG the sensor draws — and
skipping a camera nobody is due for does exactly that — re-rolls the whole run, so a single
seed moves by its own sampling noise.

This runs the same statistics over K seeds for two implementations and reports mean +/- sd
per metric, so a real regression is separable from a re-roll.

    uv run python scripts/belief_diag/ab_seeds.py --baseline /tmp/batched_base.py --seeds 8
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from jitter_report import DT, FIELD_L, FIELD_W, GATE, NEAR, _covered, _drive, _match  # noqa: E402

from pwrdrive.belief.types import TargetKind  # noqa: E402


def _load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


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


def run(mod, n_ticks, seed, n_robots=6, n_fuel=504):
    rng = np.random.default_rng(seed)
    pose, vel, z, fuel, in_play = _scene(rng, n_robots, n_fuel)
    ego = np.zeros((1, 1), np.int64)
    pipe = mod.BatchedBeliefPipeline(1, 1, ego, FIELD_L, FIELD_W)
    pipe.reset(0.0)
    acc: dict[str, list] = {k: [] for k in (
        "b_err", "r_err", "b_vel", "b_age", "r_age", "b_seen", "r_seen",
        "b_ghost", "r_ghost", "n_b", "n_r", "conf_ok", "conf_ghost",
    )}
    fuel_xy = fuel[:, :2]
    for i in range(n_ticks):
        t = DT * i
        _drive(pose, vel, t)
        b = pipe.step(
            t, DT,
            np.broadcast_to(pose, (1, n_robots, 3)),
            np.broadcast_to(z, (1, n_robots)),
            np.broadcast_to(fuel, (1, n_fuel, 3)),
            np.broadcast_to(in_play, (1, n_fuel)),
            rng,
        )
        if i < 300:
            continue
        live = b.alive[0, 0]
        is_ball = live & (b.kind[0, 0] == TargetKind.BALL)
        is_rob = live & (b.kind[0, 0] == TargetKind.ROBOT)
        ego_xy = pose[0, :2]

        bp = b.pos[0, 0][is_ball]
        err, ghost = _match(bp, fuel_xy, GATE)
        acc["b_err"].extend(err.tolist())
        acc["n_b"].append(bp.shape[0])
        if bp.shape[0]:
            acc["b_ghost"].append(float(ghost.mean()))
            acc["b_age"].extend(b.age[0, 0][is_ball].tolist())
            # A ball on the carpet is static, so the tracked speed IS the velocity error.
            acc["b_vel"].extend(
                np.linalg.norm(b.vel[0, 0][is_ball][~ghost], axis=1).tolist()
            )
            cf = b.conf[0, 0][is_ball]
            acc["conf_ok"].extend(cf[~ghost].tolist())
            acc["conf_ghost"].extend(cf[ghost].tolist())
        near_ball = fuel_xy[np.linalg.norm(fuel_xy - ego_xy, axis=1) < NEAR]
        if near_ball.size:
            acc["b_seen"].append(_covered(near_ball, bp, GATE))

        rp = b.pos[0, 0][is_rob]
        other = pose[1:, :2]
        rerr, rghost = _match(rp, other, GATE + 0.4)
        acc["r_err"].extend(rerr.tolist())
        acc["n_r"].append(rp.shape[0])
        if rp.shape[0]:
            acc["r_ghost"].append(float(rghost.mean()))
            acc["r_age"].extend(b.age[0, 0][is_rob].tolist())
        near_rob = other[np.linalg.norm(other - ego_xy, axis=1) < NEAR]
        if near_rob.size:
            acc["r_seen"].append(_covered(near_rob, rp, GATE + 0.4))
    return acc


METRICS = [
    ("ball seen% <3m", lambda a: 100 * np.mean(a["b_seen"])),
    ("ball err p50 m", lambda a: np.percentile(a["b_err"], 50)),
    ("ball err p90 m", lambda a: np.percentile(a["b_err"], 90)),
    ("ball vel p50 m/s", lambda a: np.percentile(a["b_vel"], 50)),
    ("ball vel p90 m/s", lambda a: np.percentile(a["b_vel"], 90)),
    ("ball ghost%", lambda a: 100 * np.mean(a["b_ghost"])),
    ("ball age s", lambda a: np.mean(a["b_age"])),
    ("ball tracks", lambda a: np.mean(a["n_b"])),
    ("robot seen% <3m", lambda a: 100 * np.mean(a["r_seen"])),
    ("robot err p50 m", lambda a: np.percentile(a["r_err"], 50)),
    ("robot err p90 m", lambda a: np.percentile(a["r_err"], 90)),
    ("robot ghost%", lambda a: 100 * np.mean(a["r_ghost"])),
    ("robot age s", lambda a: np.mean(a["r_age"])),
    ("robot tracks", lambda a: np.mean(a["n_r"])),
    ("conf ok", lambda a: np.mean(a["conf_ok"])),
    ("conf ghost", lambda a: np.mean(a["conf_ghost"])),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--ticks", type=int, default=1500)
    args = ap.parse_args()

    import pwrdrive.belief.batched as new

    old = _load(args.baseline, "_batched_baseline")

    cols = {}
    for tag, mod in (("old", old), ("new", new)):
        runs = [run(mod, args.ticks, s) for s in range(args.seeds)]
        cols[tag] = {n: np.array([f(a) for a in runs]) for n, f in METRICS}

    print(f"{args.seeds} seeds x {args.ticks} ticks, 6 robots, 504 fuel  (mean +/- sd)")
    print(f"{'metric':<18}{'baseline':>18}{'optimised':>18}{'shift/sd':>10}")
    worst = 0.0
    for name, _ in METRICS:
        a, b = cols["old"][name], cols["new"][name]
        sd = float(np.sqrt((a.std(ddof=1) ** 2 + b.std(ddof=1) ** 2) / 2)) or 1e-12
        z = (b.mean() - a.mean()) / sd
        worst = max(worst, abs(z))
        print(
            f"{name:<18}{a.mean():9.3f} +/-{a.std(ddof=1):5.3f}"
            f"{b.mean():9.3f} +/-{b.std(ddof=1):5.3f}{z:+10.2f}"
        )
    print(f"\nlargest shift: {worst:.2f} sd")


if __name__ == "__main__":
    main()
