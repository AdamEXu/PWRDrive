"""Arrival rate against command delay for both versions and the baseline, from `arena_compare`.

uv run python -m pwrdrive.learned_driving.plot_delay
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .arena_compare import OUT  # noqa: E402

SERIES = {
    "v2": ("version 2", "#257de0", "-", "o"),
    "baseline": ("baseline, retuned", "#f47230", "--", "s"),
    "v1": ("version 1", "#00b894", ":", "D"),
}
INK, MUTED, RULE = "#191919", "#666666", "#c2c2c2"
PANELS = (
    ("arrived", "Arrived"),
    ("timed_out", "Ran out of time"),
    ("structure_crash", "Crashed into a structure"),
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=OUT / "delay_curve.png")
    args = p.parse_args()
    curve = json.loads((OUT / "report.json").read_text())["delay"]
    ms = curve["ms"]
    fig = plt.figure(figsize=(12.5, 6.4), facecolor="white", layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(2.1, 1))
    axes = [fig.add_subplot(g) for g in (grid[:, 0], grid[0, 1], grid[1, 1])]
    for ax, (key, title) in zip(axes, PANELS, strict=True):
        for who, (label, color, dash, marker) in SERIES.items():
            rows = [d[key] for d in curve[who]]
            y = [100 * r["rate"] for r in rows]
            low, high = ([100 * r[k] for r in rows] for k in ("lo", "hi"))
            ax.fill_between(ms, low, high, color=color, alpha=0.15, lw=0)
            ax.plot(
                ms,
                y,
                color=color,
                ls=dash,
                lw=2,
                marker=marker,
                ms=5,
                label=label,
                clip_on=False,
                zorder=3,
            )
            if ax is axes[0]:
                lift = 0 if y[-1] > 3 else 7
                ax.annotate(f"{label}  {y[-1]:.0f}%", (ms[-1], y[-1]), xytext=(8, lift),
                            textcoords="offset points", va="center", color=INK, fontsize=10)  # noqa: E501 # fmt: skip
        ax.set_title(f"{title}, % of episodes", loc="left", fontsize=11, color=INK)
        ax.set_ylim(0, 102)
        ax.set_xlim(-4, 318 if ax is axes[0] else 266)
        ax.set_xticks(range(0, 261, 20 if ax is axes[0] else 60))
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(RULE)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.grid(axis="y", color="#e7e7e7", lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("command delay of every robot, ms", color=MUTED, fontsize=9)
    axes[0].legend(frameon=False, loc="lower left", labelcolor=INK)
    fig.suptitle(
        "Held-out arrivals by command delay, arena rules (contact is legal)\n",
        x=0.01, ha="left", fontsize=13, color=INK,
    )  # fmt: skip
    fig.supxlabel(
        f"{curve['episodes_per_point']} episodes per point, the seven scripted line-ups in equal "
        "parts; shading is the 95% interval. Trained on 20-80 ms (version 1) and 20-260 ms "
        "(version 2).",
        x=0.01, ha="left", fontsize=9, color=MUTED,
    )  # fmt: skip
    fig.savefig(args.out, dpi=150)
    print(args.out)


if __name__ == "__main__":
    main()
