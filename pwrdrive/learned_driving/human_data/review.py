"""Contact sheets of randomly drawn labels, for judging them by eye.

    uv run python -m pwrdrive.learned_driving.human_data.review --label defend

Each panel shows the field from above with the robots' paths, a dot every second numbered from
the start of the label, and below it the speeds and, for pairs, the distance between the two.
"""

from __future__ import annotations

import argparse

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .clean import DT, PROCESSED, load_tracks
from .segments import LABELS, match_of, read

PER_SHEET = 15
MAIN, OTHER, REST = "#d1495b", "#00798c", "#b8b8b8"


def draw(label: str, count: int, seed: int, split: str) -> list[dict]:
    """`count` labels, spread evenly over the seasons."""
    table = read(label, split)
    year = np.array([int(e[:4]) for e in table["event"]])
    rng = np.random.default_rng(seed)
    picked = []
    for k, y in enumerate((2022, 2023, 2024)):
        rows = np.flatnonzero((year == y) & ~table["endgame"])
        picked += rng.choice(rows, (count + 2 - k) // 3, replace=False).tolist()
    return [{c: v[i] for c, v in table.items()} for i in picked]


def panel(axes, row: dict, split: str) -> None:
    field, strip = axes
    m = match_of(load_tracks(row["event"], split), row["match"])
    a, b, r, j = row["start"], row["end"], row["robot"], row.get("other")
    around = 30
    lo, hi = max(a - around, 0), min(b + around, m.pos.shape[1])
    for edge in m.rules.field.arrays.edges:
        field.plot(edge[[0, 2]], edge[[1, 3]], color="k", lw=0.8)
    for q in range(6):
        colour = MAIN if q == r else OTHER if q == j else REST
        field.plot(*m.pos[q, lo:hi].T, color=colour, lw=0.7, ls=":" if q in (r, j) else "-")
        field.plot(*m.pos[q, a:b].T, color=colour, lw=2.2 if q in (r, j) else 1.0)
        if q in (r, j) or j is None:
            every = 10 if b - a < 150 else 20
            for t in range(a, b, every):
                field.plot(*m.pos[q, t], "o", color=colour, ms=3.5)
                if q in (r, j):
                    field.annotate(str((t - a) // 10), m.pos[q, t], fontsize=7, color=colour)
    if j is not None:
        for t in range(a, b, 10):
            field.plot(*m.pos[[r, j], t].T, color="k", lw=0.5, alpha=0.5)
    shown = m.pos[[r] if j is None else [r, j], a:b].reshape(-1, 2)
    low, high = np.nanmin(shown, 0), np.nanmax(shown, 0)
    half = max((high - low).max() / 2 + 0.8, 2.0)
    centre = (low + high) / 2
    field.set(xlim=centre[0] + np.array([-half, half]), ylim=centre[1] + np.array([-half, half]))
    field.set_aspect("equal")
    field.set_xticks([])
    field.set_yticks([])
    notes = {"stop": ("place", "touch_and_go"), "trip": ("free", "path_m", "route_m"),
             "cycle": ("to_score_s", "at_score_s", "to_pickup_s"),
             "around_structure": ("structure", "clearance_m"),
             "around_robot": ("pass_m", "sideways_m", "other_speed"),
             "follow": ("gap_median_m", "same_team")}.get(
                 row["label"], ("goal_side", "lead", "evidence"))  # fmt: skip
    text = " ".join(f"{n}={row[n]:.2f}" if isinstance(row[n], float) else f"{n}={row[n]}"
                    for n in notes)  # fmt: skip
    field.set_title(f"{row['n']}. {row['key']} {row['duration_s']:.1f}s\n{text}", fontsize=8)
    t = (np.arange(lo, hi) - a) * DT
    strip.plot(t, m.speed[r, lo:hi], color=MAIN, lw=1)
    if j is not None:
        strip.plot(t, m.speed[j, lo:hi], color=OTHER, lw=1)
        strip.plot(t, np.hypot(*(m.pos[r, lo:hi] - m.pos[j, lo:hi]).T), color="k", lw=1)
    strip.axvspan(0, (b - a) * DT, color="#eeeeee")
    strip.axhline(1.0, color="#999999", lw=0.4)
    strip.set_ylim(0, 4)
    strip.tick_params(labelsize=6)


def sheets(label: str, count: int, seed: int, split: str) -> list:
    rows = draw(label, count, seed, split)
    out = []
    for first in range(0, len(rows), PER_SHEET):
        fig = plt.figure(figsize=(20, 15))
        grid = fig.add_gridspec(6, 5, height_ratios=[4, 1] * 3, hspace=0.35, wspace=0.08)
        for k, row in enumerate(rows[first : first + PER_SHEET]):
            row |= {"n": first + k + 1, "label": label}
            at = 2 * (k // 5), k % 5
            panel((fig.add_subplot(grid[at]), fig.add_subplot(grid[at[0] + 1, at[1]])), row, split)
        path = PROCESSED / split / "review" / f"{label}_{seed}_{first // PER_SHEET + 1}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=75, bbox_inches="tight")
        plt.close(fig)
        out.append(path)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", choices=LABELS, required=True, nargs="+")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    for label in args.label:
        for path in sheets(label, args.count, args.seed, "development"):
            print(path.resolve())


if __name__ == "__main__":
    main()
