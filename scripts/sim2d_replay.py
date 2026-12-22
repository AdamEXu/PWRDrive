"""Replay real driver input through ``pwrdrive.sim2d`` and score it exactly as the 3D sim is.

Every metric, segment selection rule, window placement rule and reference channel is imported
from ``scripts/sim/replay.py`` (which owns them and is not modified here). The only thing this
file replaces is the simulator being driven, so the two numbers are directly comparable.

Usage::

    uv run python scripts/sim2d_replay.py <file.wpilog> [--json-out PATH] [--randomize]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "scripts" / "sim"))

import replay  # noqa: E402
from replay import DT, HZ, SAFE_BOX, _err_stats, merge_displacement, score  # noqa: E402

from pwrdrive.sim2d import dynamics as dyn  # noqa: E402
from pwrdrive.sim2d.dynamics import FLOAT  # noqa: E402
from pwrdrive.sim2d.params import DomainRandomizer, Sim2DParams, default_params  # noqa: E402
from pwrdrive.sim2d.world import Sim2D  # noqa: E402

# replay's CH_AZ is ports (7, 13, 9, 11) = FL, FR, RL, RR, which is now sim2d's canonical
# bank order (dynamics.MODULE_CAN_IDS) and the 3D sim's `_r_m` order. No remap.
assert dyn.MODULE_CAN_IDS == (7, 13, 9, 11)


def run_sim2d_window(cmd_vx, cmd_vy, cmd_omega, yaw0, *, randomize: bool, seed: int = 0):
    """2D twin of ``replay.run_sim_window``: same placement, same truncation, same outputs."""
    rot, start_pose = replay._place_window(cmd_vx, cmd_vy, yaw0)
    c, s = rot
    sim = Sim2D(
        worlds=1,
        robots=1,
        seed=seed,
        params=default_params(),
        sim_params=Sim2DParams(),
        randomizer=DomainRandomizer() if randomize else None,
        start_poses=np.asarray([start_pose], FLOAT),
    )

    n = len(cmd_vx)
    out = {k: np.full(n, np.nan) for k in ("vx", "vy", "omega", "x", "y", "yaw")}
    out["az"] = np.full((n, 4), np.nan)
    cmd = np.zeros((1, 1, 3), FLOAT)
    x0, y0, x1, y1 = SAFE_BOX
    truncated_at = None
    contacts = 0
    st = sim.state
    for i in range(n):
        cmd[0, 0, 0] = cmd_vx[i] * c - cmd_vy[i] * s
        cmd[0, 0, 1] = cmd_vx[i] * s + cmd_vy[i] * c
        cmd[0, 0, 2] = cmd_omega[i]
        sim.step(cmd)
        vx, vy = float(st.vel[0, 0, 0]), float(st.vel[0, 0, 1])
        px, py = float(st.pos[0, 0, 0]), float(st.pos[0, 0, 1])
        out["vx"][i] = vx * c + vy * s
        out["vy"][i] = -vx * s + vy * c
        out["omega"][i] = float(st.omega[0, 0])
        out["x"][i], out["y"][i] = px, py
        out["yaw"][i] = float(st.yaw[0, 0]) - math.atan2(s, c)
        out["az"][i] = st.modules.azimuth[0, 0]
        contacts += int(st.contact[0, 0])
        if not (x0 <= px <= x1 and y0 <= py <= y1):
            truncated_at = i
            for k in out:
                out[k] = out[k][: i + 1]
            break
    return out, truncated_at, (rot, start_pose), contacts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", type=Path)
    ap.add_argument("--labels-dir", type=Path, default=_REPO / "Logs" / "labeled")
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--include-brownout", action="store_true")
    ap.add_argument("--min-duration", type=float, default=0.5)
    ap.add_argument("--max-segments", type=int, default=None)
    ap.add_argument("--omega-model", choices=("effective", "code"), default="effective")
    ap.add_argument("--randomize", action="store_true", help="draw one DR world instead of nominal")
    args = ap.parse_args(argv)

    stem = args.log.stem
    labels = replay.load_labels(stem, args.labels_dir)
    grid = replay.build_grid(args.log, float(labels["t0"]), float(labels["t1"]), args.omega_model)
    segments = replay.select_segments(
        labels,
        grid,
        exclude_brownout=not args.include_brownout,
        min_duration=args.min_duration,
        require_enabled=True,
    )
    keep = [s for s in segments if s.dropped is None]
    if args.max_segments is not None:
        for s in keep[args.max_segments :]:
            s.dropped = "beyond --max-segments"
        keep = keep[: args.max_segments]

    keys = ("cvx", "cvy", "cw", "rvx", "rvy", "rw", "rwg", "rwh", "swh", "svx", "svy", "sw")
    pool: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    az_pool: list[tuple[np.ndarray, np.ndarray]] = []
    disp_parts: dict[str, list[dict]] = {}
    total_contact = 0
    for seg in keep:
        sl = slice(seg.i0, seg.i1)
        cvx, cvy, cw = grid.cmd_vx[sl], grid.cmd_vy[sl], grid.cmd_omega[sl]
        sim, trunc, (rot, pose), contacts = run_sim2d_window(
            cvx, cvy, cw, float(grid.yaw[seg.i0]), randomize=args.randomize
        )
        total_contact += contacts
        n = len(sim["vx"])
        seg.sim_truncated_at = trunc
        seg.frame_rotation_rad = float(math.atan2(rot[1], rot[0]))
        seg.start_pose = tuple(float(v) for v in pose)
        cmd = {"vx": cvx[:n], "vy": cvy[:n], "omega": cw[:n]}
        real = {
            "vx": grid.real_vx[sl][:n],
            "vy": grid.real_vy[sl][:n],
            "omega": grid.real_omega[sl][:n],
            "omega_gyro": grid.real_omega_gyro[sl][:n],
            "gyro_hold": np.clip(grid.gyro_tick[sl][:n] - seg.i0, 0, n - 1),
            "px": grid.pose_x[sl][:n],
            "py": grid.pose_y[sl][:n],
            "gx": grid.gpose_x[sl][:n],
            "gy": grid.gpose_y[sl][:n],
        }
        seg.metrics = score(cmd, real, sim)
        for key, part in seg.metrics.get("disp", {}).items():
            disp_parts.setdefault(key, []).append(part)
        for key, arr in (
            ("cvx", cmd["vx"]),
            ("cvy", cmd["vy"]),
            ("cw", cmd["omega"]),
            ("rvx", real["vx"]),
            ("rvy", real["vy"]),
            ("rw", real["omega"]),
            ("rwg", real["omega_gyro"]),
            ("rwh", real["omega"][real["gyro_hold"]]),
            ("swh", sim["omega"][real["gyro_hold"]]),
            ("svx", sim["vx"]),
            ("svy", sim["vy"]),
            ("sw", sim["omega"]),
        ):
            pool[key].append(arr)
        az_pool.append((sim["az"], grid.azimuth[sl][:n]))

    gap = np.full(31, np.nan)
    cat = {k: np.concatenate([a for arr in v for a in (arr, gap)][:-1]) for k, v in pool.items()}
    pooled = score(
        {"vx": cat["cvx"], "vy": cat["cvy"], "omega": cat["cw"]},
        {"vx": cat["rvx"], "vy": cat["rvy"], "omega": cat["rw"]},
        {"vx": cat["svx"], "vy": cat["svy"], "omega": cat["sw"]},
    )
    pooled["err"]["omega_gyro"] = _err_stats(cat["swh"], cat["rwg"])
    pooled["ref"] = {"wheel_minus_gyro": _err_stats(cat["rwh"], cat["rwg"])}
    pooled["top_omega"]["real_gyro"] = float(np.nanmax(np.abs(cat["rwg"])))
    pooled["disp"] = {k: merge_displacement(v) for k, v in disp_parts.items()}
    sa = np.concatenate([a for a, _ in az_pool])
    ra = np.concatenate([b for _, b in az_pool])
    d = np.rad2deg(np.abs((sa - ra + np.pi) % (2 * np.pi) - np.pi))
    ok = np.isfinite(d)
    pooled["azimuth_deg"] = {
        "rmse_per_module": [
            float(np.sqrt(np.nanmean(d[:, k] ** 2))) if ok[:, k].any() else float("nan")
            for k in range(4)
        ],
        "rmse": float(np.sqrt(np.nanmean(d**2))),
        "n": int(ok[:, 0].sum()),
    }
    n_real = sum(len(a) for a in pool["cvx"])
    pooled["n"], pooled["duration_s"] = n_real, float(n_real * DT)

    doc = {
        "tool": "scripts/sim2d_replay.py",
        "simulator": "pwrdrive.sim2d",
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "log": str(args.log),
        "log_stem": stem,
        "git": replay.git_revision(_REPO),
        "hz": HZ,
        "omega_model": args.omega_model,
        "randomized": bool(args.randomize),
        "alliance_sign": grid.alliance_sign,
        "contact_ticks": total_contact,
        "self_checks": [],
        "segments": [
            {
                "index": s.index,
                "t_start": s.t_start,
                "t_end": s.t_end,
                "note": s.note,
                "dropped": s.dropped,
                "sim_truncated_at": s.sim_truncated_at,
                "frame_rotation_rad": s.frame_rotation_rad,
                "start_pose": list(s.start_pose),
                "metrics": s.metrics,
            }
            for s in segments
        ],
        "pooled": pooled,
        "totals": {
            "scored_seconds": float(n_real * DT),
            "clip_linear_frac": pooled["clip_linear_frac"],
            "clip_omega_frac": pooled["clip_omega_frac"],
        },
    }
    replay.print_report(doc)
    print(f"  contact ticks in scored spans: {total_contact} (must be 0 for a clean score)")
    out = args.json_out or (_REPO / "Logs" / "replay2d" / f"{stem}_2d.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, default=float))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
