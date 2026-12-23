"""assets/robots/bumpers.csv from above, every robot to one scale.

``uv run python -m scripts.bumper_sheet OUT.png``
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

from scripts.bumper_table import TABLE

COLUMNS = 10
BAND = 0.08  # m, drawn thickness; the table has none
RING, COVERED, GAP, INK, MUTED = "#2a78d6", "#eb6834", "#d03b3b", "#0b0b0b", "#52514e"


def strip(side: str, lo: float, hi: float, length: float, width: float) -> tuple:
    """x, y, w, h of a span with the robot's front up and its left on the left."""
    if side in ("front", "rear"):
        x = -hi if side == "front" else lo
        return x, length / 2 - BAND if side == "front" else -length / 2, hi - lo, BAND
    y = -hi if side == "left" else lo
    return -width / 2 if side == "left" else width / 2 - BAND, y, BAND, hi - lo


def draw(ax, name: str, rows: list[dict]) -> None:
    length, width = float(rows[0]["length_m"]), float(rows[0]["width_m"])
    ax.add_patch(Rectangle((-width / 2, -length / 2), width, length, color=RING, lw=0))
    ax.add_patch(Rectangle((BAND - width / 2, BAND - length / 2), width - 2 * BAND,
                           length - 2 * BAND, color="white", lw=0))  # fmt: skip
    notes = []
    for r in (r for r in rows if r["side"]):
        lo, hi, cover = (float(r[k]) for k in ("from_m", "to_m", "cover"))
        x, y, w, h = strip(r["side"], lo, hi, length, width)
        if r["what"] == "gap":
            ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=GAP, lw=1.2, ls=(0, (2, 1.5))))
            notes.append(f"{r['side']} gap {1e3 * (hi - lo):.0f}")
        else:
            ax.add_patch(Rectangle((x, y), w, h, fc=COVERED, ec="white", hatch="////", lw=0))
            notes.append(f"{r['side']} {100 * cover:.0f}% covered")
    if rows[0]["profile"] not in ("", "level"):
        notes.append("not level")
    if "not recorded" in rows[0]["what"]:
        notes.append("mechanisms\nunknown")
    ax.text(0, 0, "\n".join(notes), ha="center", va="center", fontsize=8, color=INK)
    held = rows[0]["split"] == "held_out"
    ax.set_title(name.replace("4765-2026-", "ours, ") + (" [held out]" if held else ""),
                 fontsize=10, color=INK, weight="bold" if held else "normal", pad=3)  # fmt: skip
    ax.text(0, -0.53, f"{1e3 * length:.0f} x {1e3 * width:.0f}", ha="center", va="top", fontsize=8,
            color=MUTED)  # fmt: skip
    ax.set(xlim=(-0.55, 0.55), ylim=(-0.62, 0.52), aspect="equal")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    args = p.parse_args()
    robots = defaultdict(list)
    with TABLE.open(newline="") as fh:
        for r in csv.DictReader(fh):
            robots[r["robot"]].append(r)
    lines = -(-len(robots) // COLUMNS)
    fig, axes = plt.subplots(lines, COLUMNS, figsize=(2.0 * COLUMNS, 2.25 * lines + 1.1))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (name, rows) in zip(axes.flat, robots.items(), strict=False):
        draw(ax, name, rows)
    held = sum(rows[0]["split"] == "held_out" for rows in robots.values())
    fig.suptitle(f"Bumpers from above, front up, length x width in mm: {len(robots)} entries, "
                 f"{held} held out", fontsize=15, color=INK, y=0.995)  # fmt: skip
    fig.legend(
        handles=[
            Patch(color=RING, label="bumper (drawn 80 mm thick)"),
            Patch(fc=COVERED, ec="white", hatch="////",
                  label="mechanism over it: mean share of the face hidden"),
            Patch(fc="white", ec=GAP, ls="--", label="gap, width in mm"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=3, frameon=False, fontsize=11,
    )  # fmt: skip
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.925, wspace=0.05, hspace=0.14)
    fig.savefig(args.out, dpi=130, facecolor="white")


if __name__ == "__main__":
    main()
