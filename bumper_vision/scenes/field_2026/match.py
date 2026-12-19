"""Believable 2026 match poses: the 2025 planner with this field's obstacles and places.

Robots keep off the bumps. The generated robots are too tall for the trench arms, so they stop just before or after one;
a low camera may stand below an arm or inside a tower.
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "render"))
import match as shared
from match import gap, rectangle  # noqa: F401

from . import layout

# The shared planner draws these action names; each stands for a place on this field.
PLACES = {"reef": "hub", "barge": "trench", "station": "wall"}
LOW_CAMERA = 0.5
# The only robot types whose held game piece is FUEL; the others would carry CORAL or ALGAE.
FUEL_CARRIERS = ("turret_hopper", "clear_hopper")


class Plan(shared.Plan):
    """Passed to randomize.setup(plan=...)."""

    def obstacles(self, space):
        return list(layout.HUBS.values()), [*layout.solid(), *layout.depots()]

    def inside(self, space, poly):
        x, y = poly[:, 0], poly[:, 1]
        return bool((x > 0.02).all() and (x < space.L - 0.02).all() and (y > 0.02).all() and (y < space.W - 0.02).all())

    def fits_field(self, poly):
        middle = poly.mean(0)
        fuel = self.space.fuel
        return self.fits(self.space, poly) and not (len(fuel) and np.hypot(*(fuel[:, :2] - middle).T).min() < 0.3)

    def camera(self, rng, space, lens):
        x, y, height, *angles = super().camera(rng, space, lens)
        own = self.polys[-1]
        near = rectangle(x, y, 0, 0.15, 0.15, 0.15)
        if any(min(gap(own, low), gap(near, low)) < 0 for low in space.low) and height > LOW_CAMERA:
            height = float(rng.uniform(0.18, LOW_CAMERA))
        self.polys += space.low
        space.polys = self.polys
        return (x, y, height, *angles)

    def propose(self, rng, space, camera, action, reach, half_width, placed):
        if action == "reef":
            hx, hy = self.reefs[int(rng.integers(2))]
            # Bumps cover the other two faces.
            face = math.pi * int(rng.integers(2))
            out, side = layout.HUB_HALF + reach + 0.04 + abs(rng.normal(0, 0.6)), rng.normal(0, 0.45)
            return hx + out * math.cos(face), hy + side, face + math.pi * (rng.random() < 0.7) + rng.normal(0, 0.15)
        if action == "station":
            # Collecting FUEL along a guardrail, or at a depot, tower or outpost.
            if rng.random() < 0.5:
                side = rng.choice((-1, 1))
                y = space.W / 2 + side * (space.W / 2 - half_width - 0.05 - abs(rng.normal(0, 0.12)))
                return rng.uniform(0.7, space.L - 0.7), y, math.pi * int(rng.integers(2)) + rng.normal(0, 0.08)
            end = int(rng.integers(2))
            places = (layout.DEPOTS, layout.TOWERS, layout.OUTPOSTS)[int(rng.integers(3))]
            x, y = places[("blue", "red")[end]]
            inward = math.pi * end
            out = reach + abs(rng.normal(0, 0.2)) + {0.35: 0.36, 0.0: 0.05}.get(round(abs(x - end * space.L), 2), 0.05)
            if places is layout.TOWERS:
                out += 1.16
            return x + out * math.cos(inward), y + rng.normal(0, 0.2), inward + math.pi * (rng.random() < 0.7) + rng.normal(0, 0.1)
        if action == "barge":
            # Entering or leaving a trench.
            hx, _ = self.reefs[int(rng.integers(2))]
            y = rng.choice((0.64, space.W - 0.64)) + rng.normal(0, 0.05)
            return hx + rng.choice((-1, 1)) * (reach + rng.uniform(0.15, 1.2)), y, rng.choice((0, math.pi)) + rng.normal(0, 0.1)
        return super().propose(rng, space, camera, action, reach, half_width, placed)

    def spec(self, robot):
        spec = super().spec(robot)
        spec["game_piece"] = spec["game_piece"] and spec["superstructure"] in FUEL_CARRIERS
        return spec

    def over_reef(self, camera, x, y, z):
        """The hubs are solid, so no robot is seen through one."""
        return False

    def robots(self, rng, space, camera):
        placed = super().robots(rng, space, camera)
        for robot in placed:
            robot["action"] = PLACES.get(robot["action"], robot["action"])
        return placed
