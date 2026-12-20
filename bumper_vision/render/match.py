"""Believable match poses: where the camera robot stands and what the other robots are doing.

Plain Python, so poses can be sampled and plotted outside Blender. Frame as in scenes/README.md.
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robots"))
from spec import footprint, sample_spec

REEF_APOTHEM, REEF_CIRCUM = 0.832, 0.961
INTAKE_REACH = 0.22
ACTIONS = {
    "near": 0.08,
    "touch": 0.07,
    "edge": 0.13,
    "contact": 0.15,
    "screened": 0.10,
    "reef": 0.17,
    "behind": 0.07,
    "station": 0.08,
    "barge": 0.05,
    "drive": 0.10,
}
COUNTS = (0.09, 0.15, 0.23, 0.24, 0.17, 0.12)
# Where the camera is: on a low or a tall robot, close to a reef looking down on it, or waiting outside the field.
VIEWS = {"low": 0.50, "high": 0.22, "reef": 0.17, "queue": 0.11}
# Above this a camera sees over the reef base, between the branches.
REEF_BASE = 0.50
HELPER = 0.2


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
    """Passed to randomize.setup(plan=...). `view` and `phase` ("match" or "setup") are known after camera()."""

    lenses = {"gopro": 0.6, "wide": 0.18, "normal": 0.22}
    # Share of frames with the camera robot's mechanism in view, and with clear plastic over the whole lens.
    mechanism, guard = 0.42, 0.10

    def __init__(self, seed):
        self.seed = seed
        self.people = []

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

    def outside(self, space, poly):
        """On the floor beside the field, between the rail and the stands."""
        x, y = poly[:, 0], poly[:, 1]
        beside = (y < -0.12).all() and (y > -2.0).all() or (y > space.W + 0.12).all() and (y < space.W + 2.0).all()
        return bool(beside and (x > 0.2).all() and (x < space.L - 0.2).all())

    def fits_anywhere(self, poly, clearance=0.03):
        if self.outside(self.space, poly):
            return all(gap(poly, other) > clearance for other in self.polys)
        return self.fits_field(poly)

    def camera(self, rng, space, lens):
        self.space = space
        self.reefs, self.polys = self.obstacles(space)
        self.view = str(rng.choice(list(VIEWS), p=list(VIEWS.values())))
        self.phase = "setup" if rng.random() < (0.6 if self.view == "queue" else 0.25) else "match"
        gopro = lens == "gopro"
        for _ in range(500):
            if self.view == "reef":
                rx, ry = self.reefs[int(rng.integers(len(self.reefs)))]
                away, distance = rng.uniform(-math.pi, math.pi), REEF_CIRCUM + 0.5 + 2.4 * rng.beta(1.2, 1.8)
                x, y = rx + distance * math.cos(away), ry + distance * math.sin(away)
                yaw = away + math.pi + rng.normal(0, 0.25)
            elif self.view == "queue":
                side = rng.choice((-1, 1))
                x, y = rng.uniform(0.9, space.L - 0.9), space.W / 2 + side * (space.W / 2 + rng.uniform(0.75, 1.4))
                if rng.random() < 0.6:
                    yaw = math.atan2(space.W / 2 - y, rng.uniform(0.15, 0.85) * space.L - x)
                else:
                    yaw = (0.0 if x < space.L / 2 else math.pi) + rng.normal(0, 0.3)
            else:
                x, y = rng.uniform(0.3, space.L - 0.3), rng.uniform(0.3, space.W - 0.3)
                if rng.random() < 0.85:
                    target = rng.uniform(0.15, 0.85) * space.L, rng.uniform(0.15, 0.85) * space.W
                    yaw = math.atan2(target[1] - y, target[0] - x) + rng.normal(0, 0.2)
                else:
                    yaw = rng.uniform(-math.pi, math.pi)
            front = rng.uniform(0.08, 0.3) if rng.random() < 0.35 else rng.uniform(0.12, 0.75)
            own = rectangle(x, y, yaw, front, 0.88 - front, 0.44)
            if self.view == "queue" or self.fits(space, own):
                break
        self.front = front
        self.polys.append(own)
        if self.view == "low":
            if gopro:
                height, pitch = rng.triangular(0.18, 0.32, 0.85), np.clip(rng.normal(0.5, 5), -14, 14)
            else:
                height, pitch = rng.triangular(0.18, 0.40, 1.0), np.clip(rng.normal(2, 8), -20, 20)
        elif self.view == "high":
            height, pitch = rng.triangular(0.65, 0.95, 1.35), np.clip(rng.normal(-15, 8), -38, 2)
        elif self.view == "reef":
            height = rng.triangular(0.6, 0.95, 1.4)
            pitch = math.degrees(math.atan2(0.55 - height, distance)) * rng.uniform(0.4, 1.1) + rng.normal(0, 5)
        else:
            height, pitch = rng.triangular(0.35, 0.8, 1.5), np.clip(rng.normal(-5, 7), -25, 10)
        return x, y, float(height), yaw, math.radians(float(pitch)), math.radians(float(rng.normal(0, 1.6)))

    def over_reef(self, camera, x, y, z):
        """Whether the line from the lens to (x, y, z) crosses a reef above its base, so through the branches."""
        start, end = np.array((camera["x"], camera["y"], camera["z"])), np.array((x, y, z))
        line = end - start
        for reef in self.reefs:
            along = np.linspace(0, 1, 60)
            points = start + along[:, None] * line
            off = np.hypot(points[:, 0] - reef[0], points[:, 1] - reef[1])
            if off.min() < 0.75 and points[off < REEF_APOTHEM + 0.05, 2].min() > REEF_BASE:
                return True
        return False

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
        bearing = camera["yaw"] + rng.uniform(-0.95, 0.95) * half
        if action == "touch":
            distance = self.front + half_width + rng.uniform(0.02, 0.3)
            bearing = camera["yaw"] + rng.uniform(-0.6, 0.6) * half
        elif action == "edge":
            distance = rng.uniform(0.9, 3.4)
            side = rng.choice((-1, 1))
            bearing = camera["yaw"] + side * (half + rng.uniform(-0.5, 0.7) * math.atan(0.45 / distance))
        elif action == "behind":
            reef = min(self.reefs, key=lambda r: abs(math.remainder(math.atan2(r[1] - camera["y"], r[0] - camera["x"]) - camera["yaw"], 2 * math.pi)))
            away = math.hypot(reef[0] - camera["x"], reef[1] - camera["y"])
            distance = away + REEF_CIRCUM + reach + rng.uniform(0.02, 3.0)
            bearing = math.atan2(reef[1] - camera["y"], reef[0] - camera["x"]) + rng.normal(0, 0.45) / away
        elif action == "screened" and placed:
            other = placed[int(rng.integers(len(placed)))]
            distance = other["distance"] + other["half_width"] + reach + rng.uniform(0.03, 1.4)
            bearing = math.atan2(other["y"] - camera["y"], other["x"] - camera["x"]) + rng.normal(0, 0.3) / distance
        else:
            distance = rng.uniform(0.75, 2.6) if action == "near" else rng.uniform(2.2, 12)
        yaw = rng.uniform(-math.pi, math.pi)
        x, y = camera["x"] + distance * math.cos(bearing), camera["y"] + distance * math.sin(bearing)
        if self.view == "queue" and action in ("near", "touch", "edge", "screened"):
            # The queue runs along the rail.
            lane = space.W + 1.05 if camera["y"] > space.W else -1.05
            y, yaw = lane + rng.normal(0, 0.12), math.pi * int(rng.integers(2)) + rng.normal(0, 0.12)
        return x, y, yaw

    def spec(self, robot):
        return sample_spec(robot["spec_seed"], robot["alliance"], cart=robot["cart"], bumpers_on=robot["bumpers_on"])

    def state(self, rng):
        """How a robot stands: on the carpet, on a cart, or lifted by two people."""
        robot = {"cart": False, "bumpers_on": True, "lift": 0.0}
        if self.phase == "setup":
            roll = rng.random()
            if roll < 0.45:
                robot |= {"cart": True, "bumpers_on": bool(rng.random() > 0.08)}
            elif roll < 0.67:
                robot["lift"] = float(rng.uniform(0.25, 0.75))
        return robot

    def attend(self, rng, robot, front, back, half_width):
        """People who lift, push or work on a robot, where there is room."""
        spots = []
        if robot["lift"]:
            pose = "lift" if robot["lift"] > 0.5 else "bend"
            spots = [(pose, 0, side * (half_width + 0.34), -side * math.pi / 2) for side in (-1, 1)]
        elif robot["cart"] and rng.random() < 0.5:
            spots = [("push", -back - 0.5, 0, 0.0)]
        elif self.phase == "setup" and rng.random() < 0.5:
            side = rng.choice((-1, 1))
            pose = str(rng.choice(("kneel", "crouch", "bend", "stand")))
            spots = [(pose, rng.uniform(-0.3, 0.3), side * (half_width + rng.uniform(0.3, 0.5)), -side * math.pi / 2 + rng.normal(0, 0.3))]
        c, s = math.cos(robot["yaw"]), math.sin(robot["yaw"])
        for pose, along, across, turn in spots:
            x, y = robot["x"] + c * along - s * across, robot["y"] + s * along + c * across
            poly = rectangle(x, y, 0, HELPER, HELPER, HELPER)
            if self.fits_anywhere(poly, -0.1):
                self.polys.append(poly)
                self.people.append((pose, float(x), float(y), robot["yaw"] + turn))

    def robots(self, rng, space, camera):
        count = int(rng.choice(len(COUNTS), p=COUNTS))
        # Two teammates and three opponents are the most others a camera robot can see.
        ours, theirs = rng.permutation(["red", "blue"])
        alliances = [str(a) for a in rng.permutation([ours] * 2 + [theirs] * 3)]
        half = math.radians(camera["hfov_deg"]) / 2
        odds = np.array(list(ACTIONS.values()))
        odds[list(ACTIONS).index("behind")] *= 8 if camera["z"] > 0.75 else 0
        placed, sizes = [], []
        for k in range(count):
            robot = {"alliance": alliances.pop(), "spec_seed": self.seed * 10 + k, **self.state(rng)}
            action = str(rng.choice(list(ACTIONS), p=odds / odds.sum()))
            front, back, half_width = footprint(self.spec(robot))
            low = robot["lift"] + 0.11
            for attempt in range(160):
                # After many failures fall back to anywhere in view.
                now = action if attempt < 80 else "drive"
                x, y, yaw = self.propose(rng, space, camera, now, front, half_width, placed)
                distance = math.hypot(x - camera["x"], y - camera["y"])
                bearing = math.remainder(math.atan2(y - camera["y"], x - camera["x"]) - camera["yaw"], 2 * math.pi)
                limit = half + math.atan(0.5 / max(distance, 0.5)) if now in ("edge", "touch") else half * 1.05
                if abs(bearing) > limit and rng.random() > 0.02:
                    continue
                if now == "behind" and not self.over_reef(camera, x, y, low):
                    continue
                poly = rectangle(x, y, yaw, front, back, half_width)
                if not (self.fits(space, poly, 0.01) or self.outside(space, poly) and self.fits_anywhere(poly, 0.01)):
                    continue
                self.polys.append(poly)
                space.take(x, y, math.hypot(front, half_width))
                robot |= {"x": float(x), "y": float(y), "yaw": float(yaw), "distance": distance, "action": now, "half_width": half_width}
                placed.append(robot)
                sizes.append((front, back, half_width))
                break
        for robot, size in zip(placed, sizes):
            self.attend(rng, robot, *size)
        return placed
