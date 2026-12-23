"""The 2026 field in the learned driver's plan-view format, made from the CAD-derived field file.

    uv run python -m pwrdrive.dash_sim.field_2026          # rewrite the plan file
    uv run python -m pwrdrive.dash_sim.field_2026 --check  # fail if it is out of date

Hubs, towers and the trench legs are walls. Bumps are zones, which a robot that can cross them
drives over, slowly. Trench openings are passages, driven under along their length. The outposts
stand outside the field.
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

from pwrdrive.core.bump_shape import bump_shape
from pwrdrive.learned_driving.field import REPO_ROOT

SOURCE = REPO_ROOT / "assets" / "field" / "rebuilt_2026_v2.toml"
PLAN = REPO_ROOT / "assets" / "field" / "rebuilt_2026_v2_plan.toml"
MIN_SIZE = 0.02


def trench_legs(t: dict) -> list[tuple[str, float, float, float, float]]:
    """Mirrors `pwrdrive.core.model.trench_legs`, which needs MuJoCo to import."""
    cx, cy = t["center"]
    hx = float(t["depth_x"]) / 2.0
    half_clear = float(t["clear_span"]) / 2.0
    lo_arm, hi_arm = float(t["arm_lo"]), float(t["arm_hi"])
    out = []
    for tag, lo, hi in (("leg_lo", lo_arm, cy - half_clear), ("leg_hi", cy + half_clear, hi_arm)):
        if hi - lo >= MIN_SIZE:
            out.append((f"{t['name']}_{tag}", float(cx), (lo + hi) / 2.0, hx, (hi - lo) / 2.0))
    return out


def boxes(raw: dict) -> list[tuple[str, float, float, float, float]]:
    length, width = raw["field"]["length"], raw["field"]["width"]
    found = []
    for key in ("hubs", "towers", "outposts"):
        for e in raw.get(key, []):
            found.append((e["name"], *e["center"], e["half"][0], e["half"][1]))
    for t in raw.get("trenches", []):
        found += trench_legs(t)
    out = []
    for name, cx, cy, hx, hy in found:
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
        lines += ["", "[[passages]]", f'name = "{name}"', 'axis = "x"',
                  f"rect = [{x0:.4f}, {y0:.4f}, {x1:.4f}, {y1:.4f}]"]  # fmt: skip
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
