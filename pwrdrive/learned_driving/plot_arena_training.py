"""Draw version 2's learning curve beside version 1 and the baseline, all on the validation
episodes that checkpoints are chosen on.

    uv run python -m pwrdrive.learned_driving.plot_arena_training main def_scratch joint

Runs are given in the order they continue one another; steps and minutes carry on across them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .arena_config import ARENA_RUNS as RUNS  # noqa: E402
from .arena_config import DRIVER_LINEUPS  # noqa: E402
from .arena_policy import CHECKPOINTS  # noqa: E402

V2, BASELINE, V1 = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED = "#0b0b0b", "#52514e"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+")
    p.add_argument("--picked", type=Path, help="mark this driver checkpoint")
    p.add_argument("--references", type=Path, default=CHECKPOINTS / "eval")
    p.add_argument("--out", type=Path, default=CHECKPOINTS / "learning_curve.png")
    args = p.parse_args()
    names = [k.name.lower() for k in DRIVER_LINEUPS]

    rows, starts = [], []
    for run in args.runs:
        mine = [json.loads(line) for line in (RUNS / run / "log.jsonl").open()]
        points = [r for r in mine if "validation" in r]
        starts.append((mine[0]["steps"] / 1e6, run))
        rows += points
    minutes = rows[-1]["seconds"] / 60
    steps = [r["steps"] / 1e6 for r in rows]
    reference = {}
    for name in ("baseline", "v1"):
        r = json.loads((args.references / f"select_{name}.json").read_text())["results"]
        reference[name] = {k: 100 * r[k]["arrived"] for k in names}
        reference[name]["score"] = sum(reference[name].values()) / len(names)

    fig = plt.figure(figsize=(13, 12), layout="constrained", facecolor="#fcfcfb")
    grid = fig.add_gridspec(5, 3, height_ratios=(1.5, 1.1, 1, 1, 1))
    top, duel = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, :])
    panels = [fig.add_subplot(grid[2 + i // 3, i % 3]) for i in range(len(names))]
    for ax in (top, duel, *panels):
        ax.set_facecolor("#fcfcfb")
        ax.set_ylim(0, 103)
        ax.set_xlim(0, steps[-1] * 1.01)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#c3c2b7")
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.grid(axis="y", color="#e1e0d9", lw=0.8)
        ax.set_axisbelow(True)

    def versus(ax, key):
        ax.plot(steps, [100 * r["validation"]["driver"][key] for r in rows], color=V2, lw=2, marker="o", ms=3, label="version 2 driver")  # noqa: E501 # fmt: skip
        ax.axhline(reference["baseline"][key], color=BASELINE, lw=2, ls="--", label="baseline")
        ax.axhline(reference["v1"][key], color=V1, lw=2, ls=":", label="version 1")

    versus(top, "score")
    top.set_ylim(40, 101)
    top.set_title("Driver: episodes that arrive, %, mean of the nine line-ups below", loc="left", fontsize=11, color=INK)  # noqa: E501 # fmt: skip
    if args.picked:
        with np.load(args.picked) as f:
            at = json.loads(str(f["meta"]))["steps"] / 1e6
        score = 100 * rows[min(range(len(steps)), key=lambda i: abs(steps[i] - at))]["validation"]["driver"]["score"]  # noqa: E501 # fmt: skip
        top.plot([at], [score], "o", ms=10, mfc="none", mec=INK, mew=1.5)
        top.annotate("saved", (at, score), xytext=(0, -17), textcoords="offset points", ha="center", fontsize=9, color=INK)  # noqa: E501 # fmt: skip
    top.legend(frameon=False, loc="center right", labelcolor=INK, ncols=3)
    for i, (x, run) in enumerate(starts[1:]):
        for ax in (top, duel):
            ax.axvline(x, color="#c3c2b7", lw=0.8)
        top.annotate(run, (x, 41), xytext=(3, 11 * (i % 2)), textcoords="offset points", fontsize=8, color=MUTED)  # noqa: E501 # fmt: skip
    for key, color, style, label in (
        ("self_arrives", V2, "-", "version 2 driver of the same age"),
        ("baseline_arrives", BASELINE, "--", "baseline"),
        ("v1_arrives", V1, ":", "version 1"),
    ):
        duel.plot(steps, [100 * r["validation"]["defender"][key] for r in rows], color=color, ls=style, lw=2, marker="o", ms=3, label=label)  # noqa: E501 # fmt: skip
    duel.set_title("Duels against the learned defender of the same age: episodes in which the driver arrives, %", loc="left", fontsize=11, color=INK)  # noqa: E501 # fmt: skip
    duel.legend(frameon=False, loc="lower right", labelcolor=INK, ncols=3)
    for ax, name in zip(panels, names, strict=True):
        versus(ax, name)
        ax.set_title(name, loc="left", fontsize=10, color=INK)
    for ax in panels[-3:]:
        ax.set_xlabel("robot decisions, millions", color=MUTED, fontsize=9)
    fig.suptitle(f"Version 2 self-play: {minutes:.0f} minutes, {steps[-1]:.0f}M robot decisions", x=0.01, ha="left", color=INK)  # noqa: E501 # fmt: skip
    fig.savefig(args.out, dpi=130)
    print(args.out)


if __name__ == "__main__":
    main()
