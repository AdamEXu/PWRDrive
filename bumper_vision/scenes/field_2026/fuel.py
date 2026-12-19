"""Where the FUEL lies: staged rows, loose balls, drifts against walls, heaps, and balls in the air.

Plain Python. Balls settle one by one into the lowest nearby gap, so they never overlap each other, the field
or a robot. They keep no momentum and ignore friction.
"""

import math

import numpy as np

from . import layout

R = layout.FUEL_RADIUS
MOST_LOOSE = 420


class Settler:
    def __init__(self, rng, polys, circles):
        self.rng, self.polys, self.circles = rng, polys, circles
        self.points = np.zeros((0, 3))

    def blocked(self, xy):
        bad = (xy[:, 0] < R) | (xy[:, 0] > layout.LENGTH - R) | (xy[:, 1] < R) | (xy[:, 1] > layout.WIDTH - R)
        for poly in self.polys:
            bad |= layout.outside(xy, poly) < R
        for x, y, r in self.circles:
            bad |= np.hypot(xy[:, 0] - x, xy[:, 1] - y) < r + R
        return bad

    def rest(self, xy):
        """Height at which a ball dropped at each xy comes to rest; infinite where it cannot be."""
        height = np.full(len(xy), R)
        if len(self.points):
            near = self.points[(np.abs(self.points[:, :2] - xy.mean(0)) < np.ptp(xy, axis=0) + 4 * R).all(1)]
            d2 = ((xy[:, None] - near[None, :, :2]) ** 2).sum(2)
            over = np.where(d2 < 4 * R * R, near[None, :, 2] + np.sqrt(np.maximum(4 * R * R - d2, 0)), 0)
            height = np.maximum(height, over.max(1, initial=0))
        return np.where(self.blocked(xy), np.inf, height)

    def drop(self, centre, spread, choices):
        """Drop one ball near `centre` and let it roll downhill. More choices give a flatter pile."""
        xy = self.rng.normal(centre, spread, (choices, 2))
        for step in (None, 0.08, 0.05, 0.03, 0.02, 0.01, 0.005):
            if step:
                xy = np.vstack((best, best + self.rng.normal(0, step, (20, 2))))
            z = self.rest(xy)
            k = int(np.argmin(z))
            if not np.isfinite(z[k]):
                return False
            best, height = xy[k], z[k]
            if height <= R + 1e-9:
                break
        self.points = np.vstack((self.points, (*best, height)))
        return True

    def place(self, point):
        """Keep a staged ball where it is if nothing stands there."""
        if not self.blocked(np.array([point[:2]]))[0]:
            self.points = np.vstack((self.points, (point[0], point[1], max(point[2], R))))


def pile_centre(rng, space):
    """Places where FUEL collects: hub exits, walls, corners, outposts, robots, and open carpet."""
    L, W = space.L, space.W
    kind = str(rng.choice(("hub", "wall", "corner", "outpost", "robot", "open"), p=(0.22, 0.22, 0.08, 0.10, 0.10, 0.28)))
    if kind == "hub":
        x, y = layout.HUBS[str(rng.choice(("red", "blue")))]
        inward = 1 if x < L / 2 else -1
        return x + inward * rng.uniform(0.75, 2.0), y + rng.normal(0, 0.6)
    if kind == "wall":
        if rng.random() < 0.6:
            return rng.uniform(0.3, L - 0.3), rng.choice((0.15, W - 0.15))
        return rng.choice((0.15, L - 0.15)), rng.uniform(0.3, W - 0.3)
    if kind == "corner":
        return rng.choice((0.2, L - 0.2)), rng.choice((0.2, W - 0.2))
    if kind == "outpost":
        x, y = layout.OUTPOSTS[str(rng.choice(("red", "blue")))]
        return (0.5 if x == 0 else L - 0.5), y + rng.normal(0, 0.3)
    if kind == "robot" and space.taken:
        x, y, r = space.taken[int(rng.integers(len(space.taken)))]
        angle = rng.uniform(0, 2 * math.pi)
        return x + (r + 0.1) * math.cos(angle), y + (r + 0.1) * math.sin(angle)
    return rng.uniform(0.3, L - 0.3), rng.uniform(0.3, W - 0.3)


def flying(rng, count):
    """Balls along arcs into a hub, and bounces."""
    out = []
    for _ in range(count):
        if not out or rng.random() < 0.3:
            x, y = layout.HUBS[str(rng.choice(("red", "blue")))]
            angle, start = rng.uniform(0, 2 * math.pi), rng.uniform(1.5, 5)
            ax, ay = np.clip(x + start * math.cos(angle), 0.5, layout.LENGTH - 0.5), np.clip(y + start * math.sin(angle), 0.5, layout.WIDTH - 0.5)
            apex = rng.uniform(2.4, 3.8)
        t = rng.uniform(0.08, 0.95)
        low, high = 0.6, layout.HUB_TOP
        # Parabola through the shooter, the hub opening and the apex half way.
        z = low + (high - low) * t + 4 * (apex - (low + high) / 2) * t * (1 - t)
        point = np.array((ax + (x - ax) * t, ay + (y - ay) * t, z))
        if all(np.linalg.norm(point - other) > 2 * R for other in out):
            out.append(point)
    return np.array(out).reshape(-1, 3)


def scatter(rng, space, staged):
    """Returns ball centres (N x 3) and a summary."""
    settler = Settler(rng, *space.occupied())
    staged = np.array(staged)
    beyond = (staged[:, 0] < 0) | (staged[:, 0] > layout.LENGTH)
    in_depot = ~beyond & ((staged[:, 0] < 1) | (staged[:, 0] > layout.LENGTH - 1))
    middle = ~beyond & ~in_depot
    mode = str(rng.choice(("few", "match", "flood", "kickoff"), p=(0.15, 0.50, 0.22, 0.13)))

    for end in (staged[:, 0] < layout.LENGTH / 2, staged[:, 0] > layout.LENGTH / 2):
        if rng.random() < 0.55:
            left = rng.uniform(0.4, 1.0)
            for point in staged[in_depot & end]:
                if rng.random() < left:
                    settler.place(point)
    if mode == "kickoff":
        # Robots have already driven into part of the block of rows.
        cut, side, left = rng.uniform(0, layout.WIDTH), rng.choice((-1, 1)), rng.uniform(0.0, 1.0)
        for point in staged[middle]:
            if side * (point[1] - cut) > 0 or rng.random() < left:
                settler.place(point)
    floor = len(settler.points)

    goal = {"few": rng.integers(0, 25), "match": rng.integers(25, 170), "flood": rng.integers(170, MOST_LOOSE), "kickoff": rng.integers(0, 60)}[mode]
    biggest = 0
    while goal > 0:
        centre = pile_centre(rng, space)
        loose = rng.random() < 0.55
        if loose:
            size, spread, choices = int(rng.integers(1, 16)), rng.uniform(0.3, 1.4), 1
        else:
            size, spread, choices = int(min(rng.lognormal(3.3, 0.8), 200)), 0.0, int(rng.integers(2, 24))
            spread = rng.uniform(0.045, 0.10) * math.sqrt(size)
        size = min(size, int(goal))
        done = sum(settler.drop(centre, spread, choices) for _ in range(size))
        goal -= size
        biggest = max(biggest, 0 if loose else done)
    points = settler.points

    held = [points]
    for end in (staged[:, 0] < 0, staged[:, 0] > layout.LENGTH):
        if rng.random() < 0.6:
            held.append(staged[end][: int(rng.integers(6, 25))])
    air = flying(rng, int(rng.integers(1, 13))) if rng.random() < 0.4 else np.zeros((0, 3))
    counts = {"mode": mode, "fuel_floor": len(points), "fuel_staged": floor, "fuel_biggest_pile": biggest, "fuel_stacked": int((points[:, 2] > 1.5 * R).sum()), "fuel_outpost": sum(map(len, held[1:])), "fuel_air": len(air)}
    return np.vstack((*held, air)), counts
