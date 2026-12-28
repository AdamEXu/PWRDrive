"""What the window shows of self-driving, as fields of `HudOverlayState`."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .goals import Kind

if TYPE_CHECKING:
    from .pilot import Pilot

GOAL_TEXT = {Kind.PICKUP: "pick up", Kind.SCORE: "shoot from here", Kind.POINT: "stop here",
             Kind.PARK: "park here"}  # fmt: skip


def overlay(pilot: Pilot, state) -> dict:
    if not pilot.engaged:
        return {}
    i, m, hub = pilot.robot, state.match, pilot.now
    red = pilot.goals.red
    us, them = (0, 1) if red else (1, 0)
    name, other = ("RED", "BLUE") if red else ("BLUE", "RED")
    doing, why = pilot.doing(state)
    left = math.ceil(hub.left)
    lit = f"ON {left} s" if hub.on else f"OFF {left} s"
    detail = (
        f"{pilot.in_zone} balls in our zone, {int(state.robot_hopper[i])} passing through",
        f"our hub ({name}) " + (f"ON, {left} s left" if hub.on else f"OFF, on in {left} s"),
        f"{name} {int(m.match_points[us])} - {other} {int(m.match_points[them])}",
        "T = off",
    )
    length, width, line = pilot.goals.length, pilot.goals.width, pilot.goals.line
    ours = pilot.goals.hubs[0 if not red else 1]
    goals = [g for g in (pilot.goal, pilot.beyond) if g is not None]
    if pilot.stop is not None:
        goals = [pilot.stop]
    return {
        "fsd_path": () if pilot.path is None else tuple(map(tuple, pilot.path.xy.tolist())),
        "fsd_goals": tuple(
            (g.x, g.y, GOAL_TEXT[g.kind] if k == 0 else f"then {GOAL_TEXT[g.kind]}")
            for k, g in enumerate(goals)
        ),
        "fsd_status": f"{doing}: {why}",
        "fsd_detail": detail,
        "fsd_zone": (*((length - line, length) if red else (0.0, line)), width, us),
        "fsd_hub": (*np.asarray(ours, dtype=float).tolist(), hub.on, lit),
        "fsd_robot": tuple(float(v) for v in state.robot_pose[i, :2]),
        "you_markers": (),
    }
