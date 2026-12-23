"""Writes `assets/robots/catalogue.toml`, in the format of `assets/robots/bumpers.toml`, from the
catalogue of robots whose teams publish their CAD.

    uv run python -m pwrdrive.sim2d.catalogue /Volumes/T9/pwrdrive-work/frc-cad

Only what the catalogue measured is taken. A robot without all four sides is left out. Parts that
reach over a bumper are left out too: the catalogue has how far they reach, not where along it.
"""

import json
import sys
from pathlib import Path

from .robots import CATALOGUE

SEAM = 32.0  # mm; the catalogue's own limit between a seam and a gap
BACK = {"front": "front", "left": "left", "back": "rear", "right": "right"}
# The `held_out` robots of `assets/robots/bumpers.csv`: no trainer may draw them.
HELD_OUT = {
    "2022-3737", "2023-695", "2024-1261", "2024-4828", "2025-525", "2025-4192", "2025-4795",
    "2026-316", "2026-359", "2026-1768", "2026-5847",
}  # fmt: skip
HEAD = """# Written by `python -m pwrdrive.sim2d.catalogue`; do not edit. Format: bumpers.toml.
# Source: {source}, {n} robots with all four sides measured in published CAD.
# Left out: {left_out}.
# In the CAD something reaches over the bumper, and is not here: {over}.
"""


def covered(side: str, at: dict) -> list[list[float]]:
    """Metres from the middle, positive to the robot's left or to its front. The catalogue counts
    from the left corner on the front and back, from the front corner on the left and right."""
    length = at["length"]
    spans = [list(map(float, s)) for s in at["covered"]]
    joined = spans[:1]
    for a, b in spans[1:]:
        if a - joined[-1][1] <= SEAM:
            joined[-1][1] = b
        else:
            joined.append([a, b])
    if joined and joined[0][0] <= SEAM:
        joined[0][0] = 0.0
    if joined and length - joined[-1][1] <= SEAM:
        joined[-1][1] = length
    return [[round((length / 2 - b) / 1000, 4), round((length / 2 - a) / 1000, 4)]
            for a, b in reversed(joined)]  # fmt: skip


def entry(r: dict) -> str:
    size = lambda k: [round(r[f"{k}_length_mm"] / 1000, 4), round(r[f"{k}_width_mm"] / 1000, 4)]  # noqa: E731
    out = [
        "[[robot]]", f'name = "{r["id"]}"', f"team = {r['team']}", f"season = {r['season']}",
        f"source = {json.dumps(r['source_url'])}", f"frame = {size('frame')}",
        f"bumper = {size('bumper_outer')}",
    ]  # fmt: skip
    if r["id"] in HELD_OUT:
        out.append('split = "held_out"')
    gaps = []
    for side, at in r["layout"].items():
        spans = covered(side, at)
        if len(spans) != 1 or spans[0][1] - spans[0][0] < at["length"] / 1000 - 1e-3:
            half = size("bumper_outer")[side in ("front", "back")] / 2
            spans = [[max(a, -half), min(b, half)] for a, b in spans]
            gaps.append(f"{BACK[side]} = {spans}")
    if gaps:
        out.append(f"covered = {{ {', '.join(gaps)} }}")
    return "\n".join(out) + "\n"


def main(folder: str):
    keep, left_out, over = [], [], []
    for path in sorted(Path(folder).glob("robots/*/record.json")):
        r = json.loads(path.read_text())
        layout = r.get("layout") or {}
        sizes = [
            r.get(f"{k}_{d}_mm") for k in ("frame", "bumper_outer") for d in ("length", "width")
        ]
        if None in sizes or set(layout) != set(BACK) or any(
            not v or v.get("covered") is None or not v.get("length") for v in layout.values()
        ):  # fmt: skip
            left_out.append(r["id"])
            continue
        keep.append(entry(r))
        if any(
            (z.get("bumper_face_hidden_share") or 0) > 0 for z in r.get("over_bumper_zone") or []
        ):
            over.append(r["id"])
    head = HEAD.format(source=Path(folder).name, n=len(keep), left_out=", ".join(left_out) or "none",
                       over=", ".join(over) or "none")  # fmt: skip
    CATALOGUE.write_text(head + "\n" + "\n".join(keep))
    print(f"{len(keep)} robots, {len(left_out)} left out: {CATALOGUE}")


if __name__ == "__main__":
    main(sys.argv[1])
