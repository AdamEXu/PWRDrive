"""Draw a training run's learning curve beside the baseline on validation seeds.

uv run python -m pwrdrive.learned_driving.plot_training --run v2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import TRAIN_RUNS as RUNS  # noqa: E402
from .config import Scenario  # noqa: E402
from .field import REPO_ROOT  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED = "#191919", "#666666"
POOL = 15  # iterations
BASELINE = REPO_ROOT / "runs" / "learned_driving" / "eval" / "baseline_validation.json"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", default="v2")
    p.add_argument("--repeat", help="a run of the same recipe with another seed")
    p.add_argument("--baseline", type=Path, default=BASELINE)
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    def read(run: str) -> list[dict]:
        return [json.loads(line) for line in (RUNS / run / "log.jsonl").open()]

    rows = read(args.run)
    baseline = json.loads(args.baseline.read_text())["results"]
    stages: dict[str, float] = {}
    for r in rows:
        stages.setdefault(r["stage"], r["steps"] / 1e6)

    def curve(rows: list[dict], key: str) -> tuple[list[float], list[float]]:
        points = [(r["steps"] / 1e6, 100 * r["validation"][key]) for r in rows if "validation" in r]
        return tuple(zip(*points, strict=True))

    fig = plt.figure(figsize=(12, 10), layout="constrained")
    grid = fig.add_gridspec(3, 3, height_ratios=(1.5, 1, 1))
    main_ax = fig.add_subplot(grid[0, :])
    panels = [fig.add_subplot(grid[1 + i // 3, i % 3]) for i in range(len(Scenario))]
    for ax in (main_ax, *panels):
        ax.set_ylim(0, 100)
        ax.set_xlim(0, rows[-1]["steps"] / 1e6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#cccccc")
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.grid(axis="y", color="#ebebeb", lw=0.8)
        ax.set_axisbelow(True)

    # Every resume restarts all environments, so its first endings are mostly early crashes.
    # Pooling iterations keeps that artefact from reading as forgetting.
    logged = [r for r in rows if "arrived" in r]
    train = []
    for i in range(0, len(logged), POOL):
        pool = logged[i : i + POOL]
        ended = sum(r["episodes"] for r in pool)
        arrived = sum(r["episodes"] * r["arrived"] for r in pool)
        train.append((pool[-1]["steps"] / 1e6, 100 * arrived / max(ended, 1)))
    main_ax.plot(*zip(*train, strict=True), color=AQUA, lw=1, label="training episodes, with exploration noise")  # noqa: E501 # fmt: skip
    main_ax.plot(*curve(rows, "all"), color=BLUE, lw=2, label="validation, all six scenarios")
    if args.repeat:
        main_ax.plot(*curve(read(args.repeat), "all"), color=BLUE, lw=1.5, ls=(0, (2, 2)), label="validation, second seed")  # noqa: E501 # fmt: skip
    main_ax.axhline(100 * baseline["all"]["arrived"], color=ORANGE, lw=2, ls="--", label="hand-written baseline, validation")  # noqa: E501 # fmt: skip
    for i, (name, start) in enumerate(stages.items()):
        if i:
            main_ax.axvline(start, color="#bbbbbb", lw=0.8)
        main_ax.annotate(name, (start, 102), xytext=(2, 10 * (i % 2)), textcoords="offset points", color=MUTED, fontsize=9, annotation_clip=False)  # noqa: E501 # fmt: skip
    main_ax.set_ylabel("episodes that arrive, %", color=INK)
    main_ax.set_xlabel("environment steps, millions", color=INK)
    main_ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    for ax, scenario in zip(panels, Scenario, strict=True):
        key = scenario.name.lower()
        ax.plot(*curve(rows, key), color=BLUE, lw=2)
        ax.axhline(100 * baseline[key]["arrived"], color=ORANGE, lw=2, ls="--")
        ax.set_title(key, loc="left", fontsize=10, color=INK)
    minutes = rows[-1]["seconds"] / 60
    fig.suptitle(
        f"Tap-to-drive policy, run {args.run}: arrival rate over {minutes:.0f} min of training",
        x=0.01,
        ha="left",
        color=INK,
    )
    out = args.out or RUNS / args.run / "learning_curve.png"
    fig.savefig(out, dpi=140)
    print(out)


if __name__ == "__main__":
    main()
