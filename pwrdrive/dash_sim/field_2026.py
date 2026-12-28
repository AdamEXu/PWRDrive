"""The 2026 field in the learned driver's plan-view format, made from the CAD-derived field file.

    uv run python -m pwrdrive.dash_sim.field_2026          # rewrite the plan file
    uv run python -m pwrdrive.dash_sim.field_2026 --check  # fail if it is out of date

Hubs, tower uprights and the trench legs are walls. Bumps are zones, which a robot that can cross
them drives over, slowly. Trench openings are passages, driven under along their length: `under` is
the height that is free and `roofs` are the arms above. `[[depots]]` are the steel edges a robot
rolls over, and `[[outposts]]` are openings in the wall: the chute balls come out of and the one at
the floor. `learned_driving.field` reads none of these last four yet. `[[gaps]]` are the openings
between a tower's uprights and the alliance wall, which no route takes.
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

from pwrdrive.core.bump_shape import bump_shape
from pwrdrive.core.field_plan import blocks, solids
from pwrdrive.learned_driving.field import REPO_ROOT

SOURCE = REPO_ROOT / "assets" / "field" / "rebuilt_2026_v2.toml"
PLAN = REPO_ROOT / "assets" / "field" / "rebuilt_2026_v2_plan.toml"
MIN_SIZE = 0.02  # m of a block inside the field


def boxes(raw: dict) -> list[tuple[str, float, float, float, float]]:
    length, width = raw["field"]["length"], raw["field"]["width"]
    out = []
    for name, cx, cy, hx, hy in blocks(raw):
        x0, x1 = max(cx - hx, 0.0), min(cx + hx, length)
        y0, y1 = max(cy - hy, 0.0), min(cy + hy, width)
        if x1 - x0 >= MIN_SIZE and y1 - y0 >= MIN_SIZE:
            out.append((name, x0, y0, x1, y1))
    return out


def bumps(raw: dict) -> list[tuple[str, float, float, float, float]]:
    out = []
    for b in raw.get("bumps", []):
        cx, cy = b["center"]
        hx, hy = float(b["depth_x"]) / 2.0, float(b["width_y"]) / 2.0
        out.append((b["name"], cx - hx, cy - hy, cx + hx, cy + hy))
    return out


def passages(raw: dict) -> list[tuple[str, float, float, float, float]]:
    """Each trench's opening, between its leg and the guardrail, driven along x."""
    width = raw["field"]["width"]
    out = []
    for t in raw.get("trenches", []):
        cx, cy = t["center"]
        hx, hy = float(t["depth_x"]) / 2.0, float(t["clear_span"]) / 2.0
        out.append((t["name"], cx - hx, max(cy - hy, 0.0), cx + hx, min(cy + hy, width)))
    return out


def gaps(raw: dict) -> list[tuple[str, float, float, float, float]]:
    """Per tower with uprights, the opening between them and its alliance wall, driven along y."""
    length = raw["field"]["length"]
    out = []
    for side in ("blue", "red"):
        posts = [b[1:] for b in boxes(raw) if b[0].startswith(f"tower_{side}_upright")]
        if posts:
            x0, y0 = (min(p[k] for p in posts) for k in (0, 1))
            x1, y1 = (max(p[k] for p in posts) for k in (2, 3))
            across = (0.0, x0) if side == "blue" else (x1, length)
            out.append((f"tower_{side}", across[0], y0, across[1], y1))
    return out


def _rect(b: dict) -> str:
    (x, y, _), (hx, hy, _) = b["at"], b["half"]
    return f"[{x - hx:.4f}, {y - hy:.4f}, {x + hx:.4f}, {y + hy:.4f}]"


def render(raw: dict) -> str:
    length, width = raw["field"]["length"], raw["field"]["width"]
    lines = [
        "# 2026 REBUILT, plan view, for pwrdrive/learned_driving. GENERATED from",
        "# rebuilt_2026_v2.toml by `uv run python -m pwrdrive.dash_sim.field_2026`; do not edit.",
        "# Frame: WPILib blue origin, metres. Bumps are zones, trench openings passages.",
        'name = "rebuilt_2026"',
        'units = "m"',
        f"boundary = [[0.0, 0.0], [{length}, 0.0], [{length}, {width}], [0.0, {width}]]",
    ]
    for name, x0, y0, x1, y1 in boxes(raw):
        v = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        points = ", ".join(f"[{x:.4f}, {y:.4f}]" for x, y in v)
        lines += ["", "[[obstacles]]", f'name = "{name}"', f"vertices = [{points}]"]
    for b, (name, x0, y0, x1, y1) in zip(raw.get("bumps", []), bumps(raw), strict=True):
        v = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        points = ", ".join(f"[{x:.4f}, {y:.4f}]" for x, y in v)
        shape = bump_shape(b)
        lines += ["", "[[terrain]]", f'name = "{name}"', 'kind = "bump"', f"vertices = [{points}]",
                  f"height = {shape.height:.5f}", f"half_top = {shape.top:.5f}",
                  f"lip = {shape.lip:.5f}"]  # fmt: skip
    for name, x0, y0, x1, y1 in passages(raw):
        roofs = [b for b in solids(raw) if b["name"].startswith(name) and "_ceiling" in b["name"]]
        lines += ["", "[[passages]]", f'name = "{name}"', 'axis = "x"',
                  f"rect = [{x0:.4f}, {y0:.4f}, {x1:.4f}, {y1:.4f}]",
                  f"under = {min(b['at'][2] - b['half'][2] for b in roofs):.4f}",
                  f"roofs = [{', '.join(_rect(b) for b in roofs)}]"]  # fmt: skip
    for name, x0, y0, x1, y1 in gaps(raw):
        lines += ["", "[[gaps]]", f'name = "{name}"',
                  f"rect = [{x0:.4f}, {y0:.4f}, {x1:.4f}, {y1:.4f}]"]  # fmt: skip
    for b in solids(raw):
        if b["name"].startswith("depot_"):
            lines += ["", "[[depots]]", f'name = "{b["name"]}"', f"rect = {_rect(b)}",
                      f"height = {b['at'][2] + b['half'][2]:.4f}"]  # fmt: skip
    walls = {w["name"].removeprefix("alliance_wall_"): w.get("opening") for w in raw["walls"]}
    for o in raw["outposts"]:
        side = o["name"].removeprefix("outpost_")
        lines += ["", "[[outposts]]", f'name = "{o["name"]}"',
                  f"chute = [{', '.join(f'{v:.4f}' for v in o['chute'])}]",
                  f"floor_opening = [{', '.join(f'{v:.4f}' for v in walls[side])}]"]  # fmt: skip
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    text = render(tomllib.loads(SOURCE.read_text()))
    if args.check:
        sys.exit(0 if PLAN.exists() and PLAN.read_text() == text else 1)
    Path(PLAN).write_text(text)
    print(PLAN)


if __name__ == "__main__":
    main()
