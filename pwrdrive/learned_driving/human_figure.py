"""One picture of how real and simulated robots compare, from the development events.

uv run python -m pwrdrive.learned_driving.human_figure --simulated <folder of human_sim>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from ..workers import WorkerPool, add_memory_options

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .human_data.figures import INK, MUTED, RULE, style, title
from .human_data.stats import APPROACH_S
from .human_fit import SEASONS, load_simulated, real, real_rows
from .human_sim import OUT

REAL, SIMULATED = "#2a78d6", "#eb6834"
PANELS = (
    ("speed_p95", "Top speed", "metres per second"),
    ("accel_p95", "Hard acceleration", "metres per second, gained each second"),
    ("stop_median", "A typical stop", "seconds"),
    ("cycle", "One round trip", "seconds: collect, score, come back"),
    ("pass_opponent", "Driving past an opponent", "metres between the robots' middles"),
    ("defend_length", "One spell of defending", "seconds on the same opponent"),
)


def bars(ax, key: str, sides: list[dict]) -> None:
    for s, (people, robots) in enumerate(sides):
        for k, (rows, colour) in enumerate(((people, REAL), (robots, SIMULATED))):
            values = rows[key].astype(float)
            low, first, middle, third, high = np.nanpercentile(values, (10, 25, 50, 75, 90))
            x = s + (k - 0.5) * 0.36
            ax.plot([x, x], [low, high], color=colour, lw=3, alpha=0.45, solid_capstyle="round")
            ax.plot([x, x], [first, third], color=colour, lw=10, alpha=0.75, solid_capstyle="butt")
            ax.plot(x, middle, "o", color="white", mec=colour, mew=2.5, ms=10, zorder=3)
            side = -1 if k == 0 else 1
            ax.annotate(f"{middle:.1f}", (x, middle), xytext=(11 * side, 0), fontsize=10,
                        textcoords="offset points", ha="right" if k == 0 else "left",
                        va="center", color=INK)  # fmt: skip
    ax.set_xticks(range(len(SEASONS)), [str(y) for y in SEASONS])
    ax.set_xlim(-0.62, len(SEASONS) - 0.38)
    ax.set_ylim(0)
    style(ax)


def swerve(ax, sides: list[tuple[dict, dict]], same: bool) -> None:
    ahead = 2.0 - APPROACH_S
    show = ahead > 0.55
    for k, colour in enumerate((REAL, SIMULATED)):
        curves = np.array([pair[k]["excess"][same] for pair in sides]) * 100
        ax.fill_between(ahead[show], curves.min(0)[show], curves.max(0)[show], color=colour,
                        alpha=0.15, lw=0)  # fmt: skip
        ax.plot(ahead[show], curves.mean(0)[show], color=colour, lw=2.5)
    ax.axhline(0, color=RULE, lw=1)
    ax.set_xlim(2.0, 0.6)
    ax.set_xlabel("seconds left before they would meet", color=MUTED, fontsize=10)
    style(ax)


def draw(sides: list[tuple[dict, dict]], people: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(18, 10), layout="constrained")
    spots = [axes[0, 0], axes[0, 1], axes[0, 2], axes[0, 3], axes[1, 0], axes[1, 1]]
    rows = [(p, s[1]["rows"]) for p, s in zip(people, sides, strict=True)]
    for ax, (key, name, unit) in zip(spots, PANELS, strict=True):
        bars(ax, key, rows)
        title(ax, name, unit)
    for ax, same, who in ((axes[1, 2], True, "a teammate"), (axes[1, 3], False, "an opponent")):
        swerve(ax, sides, same)
        title(ax, f"Steering around {who}", "extra room made beyond chance, centimetres")
    marks = [
        plt.Line2D([], [], color=c, lw=10, label=t)
        for c, t in ((REAL, "real robots, driven by people"), (SIMULATED, "simulated robots"))
    ]
    fig.legend(handles=marks, loc="outside upper right", ncols=2, frameon=False, fontsize=12,
               labelcolor=INK)  # fmt: skip
    fig.suptitle("How close the simulated robots come to real ones", x=0.01, ha="left",
                 fontsize=19, color=INK)  # fmt: skip
    counts = ", ".join(
        f"{y}: {r['matches']} and {s['matches']}" for y, (r, s) in zip(SEASONS, sides, strict=True)
    )
    fig.supxlabel(
        "Ring: the middle robot. Thick bar: the middle half of robots. Thin bar: the middle 80%. "
        "Steering: how much farther a robot turns away from one in its path than it would by "
        "chance; line: mean of three seasons,\nband: their range. "
        f"Matches, real and simulated: {counts}. Both were measured by the same program. "
        "The real matches are the ones used for building,\nnot the ones kept aside for the final "
        "test.",
        x=0.01, ha="left", fontsize=10.5, color=MUTED,
    )  # fmt: skip
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--simulated", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT / "figures" / "real_and_simulated.png")
    add_memory_options(p)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with WorkerPool(args.jobs) as pool:
        sides = [
            (real(y, "all", args.jobs), load_simulated(args.simulated, y, pool, args.jobs))
            for y in SEASONS
        ]
    draw(sides, [real_rows(y, "all") for y in SEASONS], args.out)
    print(args.out.resolve())


if __name__ == "__main__":
    main()
