"""Believable 2026 match poses: the 2025 planner with this field's obstacles and places, and more hidden bumpers.

Half the cameras stand for the planned robot camera (scenes/lenses.py). Most plans ask for a bumper that is hidden to a
chosen degree: behind a robot or field structure by placing it here, or by something hide.py adds to the scene.

Robots keep off the bumps. The generated robots are too tall for the trench arms, so they stop just before or after one;
a low camera may stand below an arm or inside a tower.
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / d) for d in ("render", "robots", "scenes")]
import lenses
import match as shared
from match import gap, rectangle  # noqa: F401
from spec import SUPERSTRUCTURES, broaden, footprint, sample_spec

from . import layout

# The shared planner draws these action names; each stands for a place on this field.
PLACES = {"reef": "hub", "barge": "trench", "station": "wall"}
LOW_CAMERA = 0.5
# The only robot types whose held game piece is FUEL; the others would carry CORAL or ALGAE.
FUEL_CARRIERS = ("turret_hopper", "clear_hopper")
# Robots built for this game: hoppers and shooters low enough to pass a trench.
GAME_ROBOTS = (*FUEL_CARRIERS, "low_box", "hooded_shooter", "tilting_shooter", "ramp_bot")
# Heights of the plates on the planned robot, see docs/camera_hardware.md.
MOUNTS = (0.2527, 0.3800, 0.4747, 0.4937)
# Share of frames without a bumper, and of the rest, how often one is hidden on purpose and by what.
EMPTY, HIDE = 0.08, 0.72
MEANS = {"fuel": 0.28, "robot": 0.20, "structure": 0.17, "own": 0.21, "person": 0.14}
HIDDEN = (0.20, 0.75)
# Rough height of what stands on the floor plan, for lines of sight.
TALL, BUMP, BODY = 1.0, 0.10, 0.35
BUMPER_MIDDLE = 0.11


def hidden_share(camera, outline, blockers):
    """Share of the near sides of a robot's outline, at bumper height, behind any of the (polygon, height) blockers."""
    eye = np.array((camera["x"], camera["y"]))
    sides = np.roll(outline, -1, 0) - outline
    normals = np.stack((sides[:, 1], -sides[:, 0]), 1)
    points, weights = [], []
    for start, side, normal in zip(outline, sides, normals):
        towards = eye - (start + side / 2)
        facing = normal @ towards / (np.linalg.norm(normal) * np.linalg.norm(towards))
        if facing > 0.05:
            points.append(start + np.linspace(0.04, 0.96, 12)[:, None] * side)
            weights.append(np.full(12, facing * np.linalg.norm(side)))
    if not points:
        return 1.0
    points, weights = np.concatenate(points), np.concatenate(weights)
    blocked = np.zeros(len(points), bool)
    for poly, height in blockers:
        edges = np.roll(poly, -1, 0) - poly
        out = np.stack((edges[:, 1], -edges[:, 0]), 1)
        # Each edge keeps the part of the line of sight on its inner side.
        away, rate = ((eye - poly) * out).sum(1), (points - eye) @ out.T
        rate = np.where(np.abs(rate) < 1e-9, 1e-9, rate)
        cross = -away / rate
        enter = np.where(rate < 0, cross, -np.inf).max(1).clip(0, 1)
        leave = np.where(rate > 0, cross, np.inf).min(1).clip(0, 1)
        sight = camera["z"] + (BUMPER_MIDDLE - camera["z"]) * np.maximum(enter, leave)
        blocked |= (leave > enter + 1e-6) & (sight < height)
    return float(weights[blocked].sum() / weights.sum())


class Plan(shared.Plan):
    """Passed to randomize.setup(plan=...). `hide` is the means of hiding a bumper or None, `goal` the share to hide."""

    lenses = {"gopro": 0.25, "wide": 0.11, "normal": 0.14, "b0495": 0.25, "b0495_wide": 0.25}
    mechanism, guard = 0.24, 0.07

    def __init__(self, seed):
        super().__init__(seed)
        rng = np.random.default_rng([seed, 61])
        self.empty = bool(rng.random() < EMPTY)
        self.hide = None
        if not self.empty and rng.random() < HIDE:
            self.hide = str(rng.choice(list(MEANS), p=list(MEANS.values())))
        self.goal = float(rng.uniform(*HIDDEN))
        self.beside = bool(rng.random() < 0.55)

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
        for _ in range(60):
            x, y, height, yaw, pitch, roll = super().camera(rng, space, lens)
            if lens in lenses.NAMES and self.view == "high":
                continue
            # People only come close to a robot beside the field, or on it before and after a match.
            if self.hide != "person" or not self.beside or self.view == "queue":
                break
        if self.hide == "person" and self.view != "queue" or self.empty and rng.random() < 0.6:
            self.phase = "setup"
        if lens in lenses.NAMES:
            height, pitch = self.mount(rng)
        own = self.polys[-1]
        near = rectangle(x, y, 0, 0.15, 0.15, 0.15)
        if any(min(gap(own, low), gap(near, low)) < 0 for low in space.low) and height > LOW_CAMERA:
            height = float(rng.uniform(0.18, LOW_CAMERA))
        self.polys += space.low
        space.polys = self.polys
        return x, y, height, yaw, pitch, roll

    def mount(self, rng):
        """Height and pitch of the robot camera: mostly one of the known plates, level."""
        roll = rng.random()
        if roll < 0.65:
            height = MOUNTS[int(rng.integers(len(MOUNTS)))] + rng.normal(0, 0.015)
        else:
            height = rng.uniform(0.20, 0.60) if roll < 0.92 else rng.uniform(0.60, 0.95)
        pitch = rng.normal(0, 2) if rng.random() < 0.6 else rng.uniform(-20, 14)
        return float(height), math.radians(float(pitch))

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
        rng = np.random.default_rng([robot["spec_seed"], 26])
        kind = str(rng.choice(GAME_ROBOTS if rng.random() < 0.6 else SUPERSTRUCTURES))
        spec = broaden(sample_spec(robot["spec_seed"], robot["alliance"], kind, robot["cart"], robot["bumpers_on"]))
        spec["game_piece"] = (spec["game_piece"] or rng.random() < 0.3) and kind in FUEL_CARRIERS and not robot["cart"]
        return spec

    def over_reef(self, camera, x, y, z):
        """The hubs are solid, so no robot is seen through one."""
        return False

    def robots(self, rng, space, camera):
        if self.empty:
            if self.phase == "match" or rng.random() < 0.5:
                return []
            placed = super().robots(rng, space, camera)
            for robot in placed:
                robot["bumpers_on"] = False
        else:
            placed = super().robots(rng, space, camera)
            if self.hide:
                self.add_target(rng, space, camera, placed)
        for robot in placed:
            robot["action"] = PLACES.get(robot["action"], robot["action"])
        return placed

    def add_target(self, rng, space, camera, placed):
        """One more robot: partly behind a robot or field structure, or in plain view for hide.py to cover."""
        field = [(p, TALL) for p in layout.tall()] + [(p, BUMP) for p in layout.bumps()]
        outlines = {id(r): rectangle(r["x"], r["y"], r["yaw"], *self.size(r)) for r in placed}
        robots = [(outlines[id(r)], BODY) for r in placed if not r["cart"] and not r["lift"]]
        shares = {id(r): hidden_share(camera, outlines[id(r)], field + [b for b in robots if b[0] is not outlines[id(r)]]) for r in placed}
        half = math.radians(camera["hfov_deg"]) / 2

        def in_view(robot, near=1.0, far=6.0):
            turn = math.remainder(math.atan2(robot["y"] - camera["y"], robot["x"] - camera["x"]) - camera["yaw"], 2 * math.pi)
            return near < robot["distance"] < far and abs(turn) < half * 0.85 and robot["bumpers_on"]

        low, high = (HIDDEN if self.hide in ("robot", "structure") else (-1, 0.12))
        if any(in_view(r) and low <= shares[id(r)] <= high for r in placed):
            return
        if self.hide == "robot" and not any(in_view(r, 0.9, 4.5) for r in placed):
            blocker = self.place_one(rng, space, camera, placed, field + robots, (-1, 0.3), (1.2, 3.5), half)
            if blocker:
                robots.append((rectangle(blocker["x"], blocker["y"], blocker["yaw"], *self.size(blocker)), BODY))
        wanted = (self.goal - 0.1, self.goal + 0.1) if low > 0 else (low, high)
        means = {"robot": robots, "structure": field}.get(self.hide)
        self.place_one(rng, space, camera, placed, field + robots, wanted, (1.3, 8.0 if low > 0 else 5.0), half, means)

    def size(self, robot):
        return footprint(self.spec(robot))

    def place_one(self, rng, space, camera, placed, blockers, wanted, reach, half, means=None):
        """Add a robot whose hidden share lies in `wanted`, mostly due to `means`. Returns it, or None without room."""
        if len(placed) >= 7:
            return None
        counts = [sum(r["alliance"] == a for r in placed) for a in ("red", "blue")]
        alliance = ("red", "blue")[int(counts[0] > counts[1] or counts[0] == counts[1] and rng.random() < 0.5)]
        robot = {"alliance": alliance, "spec_seed": self.seed * 10 + 5 + len(placed) % 5, "cart": False, "bumpers_on": True, "lift": 0.0}
        front, back, half_width = self.size(robot)
        for _ in range(2500):
            distance = reach[0] + (reach[1] - reach[0]) * rng.beta(1.3, 1.6)
            bearing = camera["yaw"] + rng.uniform(-0.85, 0.85) * half
            x, y, yaw = camera["x"] + distance * math.cos(bearing), camera["y"] + distance * math.sin(bearing), rng.uniform(-math.pi, math.pi)
            poly = rectangle(x, y, yaw, front, back, half_width)
            if not self.inside(space, poly):
                continue
            if not wanted[0] <= hidden_share(camera, poly, blockers) <= wanted[1]:
                continue
            if means is not None and hidden_share(camera, poly, means) < wanted[0]:
                continue
            if not self.fits(space, poly, 0.01):
                continue
            self.polys.append(poly)
            space.take(x, y, math.hypot(front, half_width))
            robot |= {"x": float(x), "y": float(y), "yaw": float(yaw), "distance": distance, "action": "target", "half_width": half_width}
            placed.append(robot)
            return robot
        return None
