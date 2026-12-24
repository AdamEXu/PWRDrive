"""Score sim2d and the MuJoCo sim on the SAME log ticks and print both.

``scripts/sim2d_replay.py`` and ``scripts/sim/replay.py`` each place and truncate their own
replay window, so a faster simulator leaves SAFE_BOX earlier and the two pooled numbers end
up covering different ticks. This runs both per segment and cuts both to min(n_2d, n_3d)
before scoring, which is the only form of the comparison that is strictly apples-to-apples.

Azimuth is reported twice: ``rmse_mod180`` is what ``replay.score`` reports, and it is
dominated by the 180 deg drive-direction branch (a wheel pointing backwards and spinning
backwards is the same motion, and the sim starts every window at azimuth 0 while the robot
did not). ``rmse_mod90`` is the branch-invariant number and the one worth reading.

Usage::

    uv run python scripts/sim2d_vs_3d.py <file.wpilog>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "scripts" / "sim"))
sys.path.insert(0, str(_REPO / "scripts"))

import replay  # noqa: E402
from replay import _err_stats, score  # noqa: E402
from sim2d_replay import run_sim2d_window  # noqa: E402

POOL_KEYS = ("cvx", "cvy", "cw", "rvx", "rvy", "rw", "rwg", "rwh", "svx", "svy", "sw", "swh")


def _wrapped_rmse_deg(a: np.ndarray, b: np.ndarray, mod: float) -> float:
    d = np.rad2deg(np.abs((a - b + mod / 2.0) % mod - mod / 2.0))
    return float(np.sqrt(np.nanmean(d**2)))


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    log = Path(args[0])
    labels = replay.load_labels(log.stem, _REPO / "Logs" / "labeled")
    grid = replay.build_grid(log, float(labels["t0"]), float(labels["t1"]), "effective")
    segs = [
        s
        for s in replay.select_segments(
            labels, grid, exclude_brownout=True, min_duration=0.5, require_enabled=True
        )
        if s.dropped is None
    ]

    pools = {tag: {k: [] for k in POOL_KEYS} for tag in ("2d", "3d")}
    az: dict[str, list] = {"2d": [], "3d": []}
    n_total = 0
    for seg in segs:
        sl = slice(seg.i0, seg.i1)
        cvx, cvy, cw = grid.cmd_vx[sl], grid.cmd_vy[sl], grid.cmd_omega[sl]
        yaw0 = float(grid.yaw[seg.i0])
        a, _, _, _ = run_sim2d_window(cvx, cvy, cw, yaw0, randomize=False)
        b, _, _ = replay.run_sim_window(cvx, cvy, cw, yaw0)
        n = min(len(a["vx"]), len(b["vx"]))
        n_total += n
        hold = np.clip(grid.gyro_tick[sl][:n] - seg.i0, 0, n - 1)
        for tag, sim in (("2d", a), ("3d", b)):
            p = pools[tag]
            for key, arr in (
                ("cvx", cvx[:n]),
                ("cvy", cvy[:n]),
                ("cw", cw[:n]),
                ("rvx", grid.real_vx[sl][:n]),
                ("rvy", grid.real_vy[sl][:n]),
                ("rw", grid.real_omega[sl][:n]),
                ("rwg", grid.real_omega_gyro[sl][:n]),
                ("rwh", grid.real_omega[sl][:n][hold]),
                ("svx", sim["vx"][:n]),
                ("svy", sim["vy"][:n]),
                ("sw", sim["omega"][:n]),
                ("swh", sim["omega"][:n][hold]),
            ):
                p[key].append(arr)
            az[tag].append((sim["az"][:n], grid.azimuth[sl][:n]))

    gap = np.full(31, np.nan)
    res: dict = {"n_common_ticks": n_total, "scored_seconds": n_total * replay.DT}
    for tag, p in pools.items():
        cat = {k: np.concatenate([x for arr in v for x in (arr, gap)][:-1]) for k, v in p.items()}
        m = score(
            {"vx": cat["cvx"], "vy": cat["cvy"], "omega": cat["cw"]},
            {"vx": cat["rvx"], "vy": cat["rvy"], "omega": cat["rw"]},
            {"vx": cat["svx"], "vy": cat["svy"], "omega": cat["sw"]},
        )
        m["err"]["omega_gyro"] = _err_stats(cat["swh"], cat["rwg"])
        m["ref"] = {"wheel_minus_gyro": _err_stats(cat["rwh"], cat["rwg"])}
        m["top_omega"]["real_gyro"] = float(np.nanmax(np.abs(cat["rwg"])))
        sa = np.concatenate([x for x, _ in az[tag]])
        ra = np.concatenate([y for _, y in az[tag]])
        m["azimuth_deg"] = {
            "rmse_mod180": _wrapped_rmse_deg(sa, ra, 2 * np.pi),
            "rmse_mod90": _wrapped_rmse_deg(sa, ra, np.pi),
            "per_module_mod90": [_wrapped_rmse_deg(sa[:, k], ra[:, k], np.pi) for k in range(4)],
            "n": int(np.isfinite(sa[:, 0]).sum()),
        }
        res[tag] = m
    print(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
