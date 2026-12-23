"""The collected catalogue of real robots -> assets/robots/bumpers.csv.

``uv run python -m scripts.bumper_table CATALOGUE.csv [--season 2026]`` replaces the season's rows
and keeps the others. The catalogue measures front and back from the robot's left corner, left and
right from the front corner, in mm.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

TABLE = Path(__file__).parents[1] / "assets" / "robots" / "bumpers.csv"
SIDES = {"front": -1, "left": 1, "back": 1, "right": -1}  # 1: measured counter-clockwise


def spans(robot: dict) -> list[tuple]:
    rows = []
    hidden = dict(zip(robot["over_bumper_sides"].split(),
                      robot["over_bumper_face_hidden_share"].split(), strict=True))  # fmt: skip
    for side, way in SIDES.items():
        across = side in ("front", "back")
        half = float(robot[f"bumper_outer_{'width' if across else 'length'}_mm"]) / 2
        name = "rear" if side == "back" else side
        # A total of 0 means seams only, narrower than the manual counts as a gap.
        if float(robot[f"{side}_gap_total_mm"]) > 0:
            for a, b in json.loads(robot[f"{side}_gaps_mm"]):
                lo, hi = sorted((way * (a - half), way * (b - half)))
                rows.append((name, f"{lo / 1e3:.3f}", f"{hi / 1e3:.3f}", "1", "gap"))
        if float(hidden.get(side, 0)) > 0:
            rows.append((name, f"{-half / 1e3:.3f}", f"{half / 1e3:.3f}", hidden[side],
                         "mechanism over the bumper, its mean share of the face"))  # fmt: skip
    return rows or [("",) * 5]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("catalogue", type=Path)
    p.add_argument("--season", default="2026")
    args = p.parse_args()
    with TABLE.open(newline="") as fh:
        head, *old = csv.reader(fh)
    rows = [r for r in old if not r[-1].startswith(f"catalogue {args.season}")]
    with args.catalogue.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if r["season"] != args.season or r["layout_basis"] != "cad_measured":
                continue
            size = [f"{float(r[f'bumper_outer_{k}_mm']) / 1e3:.4f}" for k in ("length", "width")]
            source = f"catalogue {args.season}: {r['source_url']}"
            rows += [[r["id"], *size, *span, source] for span in spans(r)]
    with TABLE.open("w", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerows([head, *rows])
    print(f"{TABLE}: {len({r[0] for r in rows})} robots")


if __name__ == "__main__":
    main()
