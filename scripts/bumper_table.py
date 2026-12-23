"""The collected catalogue of real robots -> assets/robots/bumpers.csv.

``uv run python -m scripts.bumper_table CATALOGUE.csv`` replaces every catalogue row and keeps our
own robot's. Only robots with all four sides measured are taken. The catalogue measures front and
back from the robot's left corner, left and right from the front corner, in mm.

Held out: in each season the fifth of the robots (rounded, at least one) with the lowest SHA-256
of their id. Our own robot is always in training.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

TABLE = Path(__file__).parents[1] / "assets" / "robots" / "bumpers.csv"
SIDES = {"front": -1, "left": 1, "back": 1, "right": -1}  # 1: measured counter-clockwise
HELD_OUT = 0.2
COLUMNS = ("robot", "season", "split", "length_m", "width_m", "bottom_m", "top_m", "profile",
           "side", "from_m", "to_m", "cover", "what", "source")  # fmt: skip


def full_layout(robot: dict) -> bool:
    sizes = robot["bumper_outer_length_mm"] and robot["bumper_outer_width_mm"]
    return bool(sizes) and all(robot[f"{side}_covered_mm"] for side in SIDES)


def held_out(robots: list[dict]) -> set[str]:
    seasons = defaultdict(list)
    for r in robots:
        seasons[r["season"]].append(r["id"])
    out = set()
    for ids in seasons.values():
        ids.sort(key=lambda name: hashlib.sha256(name.encode()).hexdigest())
        out.update(ids[: max(1, round(HELD_OUT * len(ids)))])
    return out


def spans(robot: dict) -> list[dict]:
    rows = []
    hidden = dict(zip(robot["over_bumper_sides"].split(),
                      robot["over_bumper_face_hidden_share"].split(), strict=True))  # fmt: skip
    for side, way in SIDES.items():
        across = side in ("front", "back")
        half = float(robot[f"bumper_outer_{'width' if across else 'length'}_mm"]) / 2
        name = "rear" if side == "back" else side

        def span(lo, hi, cover, what, name=name):
            return {"side": name, "from_m": f"{lo / 1e3:.3f}", "to_m": f"{hi / 1e3:.3f}",
                    "cover": cover, "what": what}  # fmt: skip

        # A total of 0 means seams only, narrower than the manual counts as a gap.
        if float(robot[f"{side}_gap_total_mm"]) > 0:
            for a, b in json.loads(robot[f"{side}_gaps_mm"]):
                rows.append(span(*sorted((way * (a - half), way * (b - half))), "1", "gap"))
        if float(hidden.get(side, 0)) > 0:
            rows.append(span(-half, half, hidden[side],
                             "mechanism over the bumper, its mean share of the face"))  # fmt: skip
    if not robot["over_bumper"]:
        rows.append({"what": "mechanisms over the bumper not recorded in the catalogue"})
    return rows or [{}]


def metres(robot: dict, key: str) -> str:
    return f"{float(robot[key]) / 1e3:.4f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("catalogue", type=Path)
    args = p.parse_args()
    with TABLE.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if not r["source"].startswith("catalogue ")]
    for r in rows:
        r.setdefault("season", r["robot"].split("-")[1])
        r.setdefault("split", "train")
    with args.catalogue.open(newline="") as fh:
        robots = [r for r in csv.DictReader(fh) if full_layout(r)]
    robots.sort(key=lambda r: (-int(r["season"]), int(r["team"])))
    kept_back = held_out(robots)
    for r in robots:
        whole = {
            "robot": r["id"],
            "season": r["season"],
            "split": "held_out" if r["id"] in kept_back else "train",
            "length_m": metres(r, "bumper_outer_length_mm"),
            "width_m": metres(r, "bumper_outer_width_mm"),
            "bottom_m": metres(r, "bumper_bottom_mm"),
            "top_m": metres(r, "bumper_top_mm"),
            "profile": r["bumper_profile"],
            "source": f"catalogue {r['season']}: {r['source_url']}",
        }
        rows += [whole | span for span in spans(r)]
    with TABLE.open("w", newline="") as fh:
        out = csv.DictWriter(fh, COLUMNS, restval="", lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    print(f"{TABLE}: {len({r['robot'] for r in rows})} entries, {len(kept_back)} held out")


if __name__ == "__main__":
    main()
