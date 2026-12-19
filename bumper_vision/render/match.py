"""Believable match poses: where the camera robot stands and what the other robots are doing.

Plain Python, so poses can be sampled and plotted outside Blender. Frame as in scenes/README.md.
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robots"))
from spec import sample_spec

REEF_APOTHEM, REEF_CIRCUM = 0.832, 0.961
INTAKE_REACH = 0.22
ACTIONS = {"near": 0.15, "contact": 0.20, "reef": 0.26, "station": 0.10, "barge": 0.08, "drive": 0.21}
COUNTS = (0.09, 0.15, 0.23, 0.24, 0.17, 0.12)


def rectangle(x, y, yaw, front, back, half_width):
    c, s = math.cos(yaw), math.sin(yaw)
    corners = ((front, half_width), (-back, half_width), (-back, -half_width), (front, -half_width))
    return np.array([(x + c * a - s * b, y + s * a + c * b) for a, b in corners])


def gap(a, b):
    """Separating-axis distance between convex polygons; negative when they overlap."""
    best = -math.inf
    for poly in (a, b):
        edges = np.roll(poly, -1, 0) - poly
        normals = np.stack((edges[:, 1], -edges[:, 0]), 1) / np.linalg.norm(edges, axis=1)[:, None]
        pa, pb = a @ normals.T, b @ normals.T
        best = max(best, (pb.min(0) - pa.max(0)).max(), (pa.min(0) - pb.max(0)).max())
    return best


class Plan:
    """Passed to randomize.setup(plan=...)."""

    def __init__(self, seed):
        self.seed = seed

    def obstacles(self, space):
        reefs = [(x, y) for x, y, r in space.round if r > 0.5]
        hexes = []
        for x, y in reefs:
            angles = np.radians(30 + 60 * np.arange(6))
            hexes.append(np.stack((x + REEF_CIRCUM * np.cos(angles), y + REEF_CIRCUM * np.sin(angles)), 1))
        post = rectangle(space.L / 2, space.W / 2, 0, 0.3, 0.3, 0.3)
        cages = [rectangle(x, y, 0, 0.11, 0.11, 0.11) for x, y, _ in space.cages]
        return reefs, [*hexes, post, *cages]

    def inside(self, space, poly):
        x, y = poly[:, 0], poly[:, 1]
        corner = np.minimum(x, space.L - x) / 1.755 + np.minimum(y, space.W - y) / 1.274
        return (x > 0.02).all() and (x < space.L - 0.02).all() and (y > 0.02).all() and (y < space.W - 0.02).all() and (corner > 1.0).all()

    def fits(self, space, poly, clearance=0.03):
        return self.inside(space, poly) and all(gap(poly, other) > clearance for other in self.polys)

    def fits_field(self, poly):
        return self.fits(self.space, poly)

    def camera(self, rng, space, lens):
        self.space = space
        self.reefs, self.polys = self.obstacles(space)
        for _ in range(500):
            x, y = rng.uniform(0.3, space.L - 0.3), rng.uniform(0.3, space.W - 0.3)
            if rng.random() < 0.85:
                target = rng.uniform(0.15, 0.85) * space.L, rng.uniform(0.15, 0.85) * space.W
                yaw = math.atan2(target[1] - y, target[0] - x) + rng.normal(0, 0.2)
            else:
                yaw = rng.uniform(-math.pi, math.pi)
            front = rng.uniform(0.12, 0.75)
            own = rectangle(x, y, yaw, front, 0.88 - front, 0.44)
            if self.fits(space, own):
                break
        self.polys.append(own)
        if lens == "gopro":
            height, pitch = rng.triangular(0.18, 0.32, 0.85), np.clip(rng.normal(0.5, 5), -14, 14)
        else:
            height, pitch = rng.triangular(0.18, 0.40, 1.0), np.clip(rng.normal(2, 8), -20, 20)
        return x, y, float(height), yaw, math.radians(float(pitch)), math.radians(float(rng.normal(0, 1.6)))

    def propose(self, rng, space, camera, action, reach, half_width, placed):
        """One candidate (x, y, yaw) for a robot doing `action`."""
        half = math.radians(camera["hfov_deg"]) / 2
        if action == "reef":
            rx, ry = self.reefs[int(rng.integers(len(self.reefs)))]
            face = math.radians(60 * int(rng.integers(6)))
            out = REEF_APOTHEM + reach + 0.04 + abs(rng.normal(0, 0.25))
            side = rng.normal(0, 0.2)
            x = rx + out * math.cos(face) - side * math.sin(face)
            y = ry + out * math.sin(face) + side * math.cos(face)
            return x, y, face + math.pi * (rng.random() < 0.7) + rng.normal(0, 0.06)
        if action == "station":
            sx, sy = rng.choice((-1, 1)), rng.choice((-1, 1))
            inward = math.atan2(-sy * 1.755, -sx * 1.274)
            along = rng.uniform(0.25, 0.75)
            out = reach + 0.05 + abs(rng.normal(0, 0.15))
            x = (along * 1.755 if sx < 0 else space.L - along * 1.755) + out * math.cos(inward)
            y = ((1 - along) * 1.274 if sy < 0 else space.W - (1 - along) * 1.274) + out * math.sin(inward)
            return x, y, inward + math.pi * (rng.random() < 0.6) + rng.normal(0, 0.08)
        if action == "barge":
            return space.L / 2 + rng.choice((-1, 1)) * rng.uniform(0.6, 1.5), rng.uniform(0.6, space.W - 0.6), rng.choice((0, math.pi)) + rng.normal(0, 0.25)
        if action == "contact" and placed:
            other = placed[int(rng.integers(len(placed)))]
            side = other["yaw"] + math.pi / 2 * int(rng.integers(4)) + rng.normal(0, 0.12)
            out = reach + other["half_width"] + abs(rng.normal(0.02, 0.10)) + 0.02
            slide = rng.uniform(-0.35, 0.35)
            x = other["x"] + out * math.cos(side) - slide * math.sin(side)
            y = other["y"] + out * math.sin(side) + slide * math.cos(side)
            return x, y, side + math.pi * (rng.random() < 0.7) + rng.normal(0, 0.1)
        distance = rng.uniform(0.75, 2.6) if action in ("near", "contact") else rng.uniform(2.2, 10)
        bearing = camera["yaw"] + rng.uniform(-0.95, 0.95) * half
        return camera["x"] + distance * math.cos(bearing), camera["y"] + distance * math.sin(bearing), rng.uniform(-math.pi, math.pi)

    def robots(self, rng, space, camera):
        count = int(rng.choice(len(COUNTS), p=COUNTS))
        # Two teammates and three opponents are the most others a camera robot can see.
        ours, theirs = rng.permutation(["red", "blue"])
        alliances = [str(a) for a in rng.permutation([ours] * 2 + [theirs] * 3)]
        half = math.radians(camera["hfov_deg"]) / 2
        placed = []
        for k in range(count):
            action = str(rng.choice(list(ACTIONS), p=list(ACTIONS.values())))
            alliance = alliances.pop()
            spec = sample_spec(self.seed * 10 + k, alliance)
            depth = spec["bumper"]["depth"]
            back, half_width = spec["length"] / 2 + depth, spec["width"] / 2 + depth
            front = back + (INTAKE_REACH if spec["intake"] else 0)
            for attempt in range(160):
                # After many failures fall back to anywhere in view.
                x, y, yaw = self.propose(rng, space, camera, action if attempt < 80 else "drive", front, half_width, placed)
                bearing = math.remainder(math.atan2(y - camera["y"], x - camera["x"]) - camera["yaw"], 2 * math.pi)
                if abs(bearing) > half * 1.05 and rng.random() > 0.02:
                    continue
                poly = rectangle(x, y, yaw, front, back, half_width)
                if not self.fits(space, poly, 0.01):
                    continue
                self.polys.append(poly)
                space.take(x, y, math.hypot(front, half_width))
                distance = math.hypot(x - camera["x"], y - camera["y"])
                placed.append(
                    {"x": float(x), "y": float(y), "yaw": float(yaw), "alliance": alliance, "distance": distance, "action": action, "half_width": half_width, "spec_seed": self.seed * 10 + k}
                )
                break
        return placed
