"""Stills of trips `miss_audit` sorted: the field from above with every robot's path and where
each robot was at the end, beside the trip's route left, speed and nearest robot over time.

    uv run python -m pwrdrive.learned_driving.miss_audit --game 2026 --episodes 8000
    uv run python -m pwrdrive.learned_driving.miss_stills --tag 2026_v5+shield_700000_8000 \\
        --pick 42 263 600
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

from .eval_v5 import config as eval_config
from .field import load_field
from .miss_audit import LIMIT_S, OUT

MATE, FOE, OURS = "#2f6fb0", "#c0392b", "#111111"


def field_axes(ax, F) -> None:
    ax.add_patch(Rectangle((0, 0), F.length, F.width, fill=False, lw=1.0, color="#888"))
    for o in range(len(F.poly_n)):
        ax.add_patch(Polygon(F.poly_v[o, : F.poly_n[o]], color="#9a9a9a", lw=0))
    for z in range(len(F.zone_n)):
        ax.add_patch(Polygon(F.zone_v[z, : F.zone_n[z]], fill=False, hatch="///", lw=0.8,
                             color="#a07840"))  # fmt: skip
    for b in F.lane:
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ls=":",
                               lw=0.8, color="#3a8a3a"))  # fmt: skip
    ax.set_xlim(-0.2, F.length + 0.2)
    ax.set_ylim(-0.2, F.width + 0.2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def square(ax, x, y, h, color, yaw=0.0, **kw) -> None:
    c, s = np.cos(yaw), np.sin(yaw)
    pts = np.array([[-h, -h], [h, -h], [h, h], [-h, h]]) @ np.array([[c, s], [-s, c]])
    ax.add_patch(Polygon(pts + [x, y], fill=False, color=color, **kw))


def still(F, d: dict, j: int, row: dict, dt: float, path: Path) -> None:
    e = d["e"][j]
    n = int(e["n"])
    T = int(np.sum(np.isfinite(d["log_x"][j])))
    lim = min(T, int(round(LIMIT_S / dt)))
    xy = d["xy"][j]
    fig = plt.figure(figsize=(13, 5.2), dpi=110)
    ax = fig.add_axes([0.01, 0.03, 0.62, 0.8])
    field_axes(ax, F)
    team = d["team"][j]
    for k in range(1, n):
        color = MATE if team[k] == team[0] else FOE
        p = xy[:lim, k]
        ax.plot(p[:, 0], p[:, 1], color=color, lw=0.9, alpha=0.55)
        square(ax, p[-1, 0], p[-1, 1], d["half"][j, k], color, lw=1.4)
        ax.text(p[-1, 0], p[-1, 1], str(k), color=color, fontsize=7, ha="center", va="center")
    x, y = d["log_x"][j, :lim], d["log_y"][j, :lim]
    pts = ax.scatter(x, y, c=np.arange(lim) * dt, cmap="viridis", s=5, zorder=3)
    ax.plot(x[:: int(round(1 / dt))], y[:: int(round(1 / dt))], "o", ms=2.5, color=OURS, zorder=4)
    square(ax, x[-1], y[-1], d["half"][j, 0], OURS, lw=1.8)
    tx, ty = float(e["tx"][0]), float(e["ty"][0])
    square(ax, tx, ty, d["half"][j, 0], "#1a9a4a", lw=1.8, ls="--")
    ax.plot([e["x0"][0]], [e["y0"][0]], "s", ms=6, mfc="none", color=OURS)
    fig.colorbar(pts, ax=ax, fraction=0.025, pad=0.01, label="s")
    late = row["arrived_at"]
    ax.set_title(f"{row['class']}: {row['detail']}\nseed {row['seed']}; best {row['best']:.1f} s, "
                 f"oracle through traffic {row['oracle_best_strict']:.1f} s; "
                 + (f"arrives at {late:.1f} s if let run" if late else "not there by 30 s")
                 + f"\nturned back {row['turned_back_m']:.1f} m along the route"
                 + ("" if row.get("lane_occupied") is None else
                    f"; its trench lane held a robot {100 * row['lane_occupied']:.0f}% of it"),
                 fontsize=9)  # fmt: skip
    t = np.arange(lim) * dt
    b = fig.add_axes([0.69, 0.56, 0.29, 0.34])
    b.plot(t, d["log_path"][j, :lim], color=OURS, label="route left, m")
    b.plot(t, d["log_dist"][j, :lim], color="#1a9a4a", lw=0.8, label="to target, m")
    b.legend(fontsize=7, loc="upper right")
    b.set_xlim(0, LIMIT_S)
    b.tick_params(labelsize=7)
    c = fig.add_axes([0.69, 0.1, 0.29, 0.34])
    c.plot(t, d["log_speed"][j, :lim], color=OURS, label="speed, m/s")
    c.plot(t, np.minimum(d["log_cmd"][j, :lim], 1.0) * e["max_speed"][0], color="#777", lw=0.7,
           label="command, m/s")  # fmt: skip
    gap = np.fmin(d["log_foe_gap"][j, :lim], d["log_mate_gap"][j, :lim])
    c.plot(t, np.clip(gap, 0, 3), color=FOE, lw=0.8, label="nearest robot gap, m")
    kind = np.nan_to_num(d["log_kind"][j, :lim])
    c.fill_between(t, 0, (kind > 0) * 0.3, color="#e0a030", alpha=0.6, step="post",
                   label="filter stepped in")  # fmt: skip
    c.legend(fontsize=7, loc="upper right")
    c.set_xlim(0, LIMIT_S)
    c.set_xlabel("s", fontsize=7)
    c.tick_params(labelsize=7)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tag", required=True)
    p.add_argument("--dir", type=Path, default=OUT)
    p.add_argument("--pick", nargs="*", type=int, default=[], help="trip indices")
    p.add_argument("--klass", default=None, help="every trip of this class")
    p.add_argument("--first", type=int, default=12)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    r = json.loads((args.dir / f"{args.tag}.json").read_text())
    d = dict(np.load(args.dir / f"{args.tag}_misses.npz"))
    game_name = r["game"]
    cfg = eval_config(game_name)
    F = load_field(cfg.field_path, **cfg.field_options).arrays
    where = {int(i): j for j, i in enumerate(d["index"])}
    picks = args.pick or [int(i) for i, v in r["trips"].items() if v["class"] == args.klass]
    out = args.out or args.dir / "stills"
    out.mkdir(parents=True, exist_ok=True)
    for i in picks[: args.first] if not args.pick else picks:
        row = r["trips"][str(i)]
        name = f"{game_name}_{row['class'].replace(' ', '_')}_{i}.png"
        still(F, d, where[i], row, cfg.decision_dt, out / name)
        print(out / name)


if __name__ == "__main__":
    main()
