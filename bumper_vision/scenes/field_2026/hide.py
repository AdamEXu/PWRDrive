"""Hide part of a bumper on purpose: FUEL or people in the line of sight, or the camera robot's own parts.

Runs inside Blender on a finished scene. How much is hidden is measured by casting rays from bumper to lens; the share
kept with the labels comes from the rendered maps instead (render/boxes.py).
"""

import math

import arena
import bpy
import clutter
import extras
import lenses
import materials
import numpy as np
from chassis import roller
from mathutils import Euler, Matrix, Vector
from mesh import MeshBuilder

from . import fuel, layout, match

RAYS = 220
# Smallest bumper worth covering, in pixels of a frame 640 wide.
MIN_SIZE = (16, 5)
PLAIN_VIEW = 0.15


class Target:
    """Points spread over the near side of one bumper, with their directions in the camera's frame."""

    def __init__(self, rng, robot, spawn, camera_info, floor):
        self.root, self.spawn = robot["root"], spawn
        cover = robot["bumpers"][0]
        mesh, n = cover.data, len(cover.data.polygons)
        middle, normal, area = np.empty(n * 3), np.empty(n * 3), np.empty(n)
        mesh.polygons.foreach_get("center", middle)
        mesh.polygons.foreach_get("normal", normal)
        mesh.polygons.foreach_get("area", area)
        into = np.array(cover.matrix_world)
        middle = middle.reshape(-1, 3) @ into[:3, :3].T + into[:3, 3]
        normal = normal.reshape(-1, 3) @ into[:3, :3].T
        camera = bpy.context.scene.camera
        self.eye = np.array(camera.matrix_world.translation)
        away = self.eye - middle
        distance = np.linalg.norm(away, axis=1)
        facing = (away * normal).sum(1) / distance
        local = (middle - self.eye) @ np.array(camera.matrix_world)[:3, :3]
        spot = lenses.project(camera_info, local)
        tall = bpy.context.scene.render.resolution_y / bpy.context.scene.render.resolution_x
        inside = (np.abs(spot[:, 0]) < 0.5) & (spot[:, 1] < tall / 2) & (spot[:, 1] > tall * (floor - 0.5)) & (facing > 0.05)
        weight = np.where(inside, area * facing / distance**2, 0)
        self.points = np.zeros((0, 3))
        if inside.sum() < 30:
            return
        chosen = rng.choice(n, RAYS, p=weight / weight.sum())
        points = middle[chosen] + normal[chosen] * 0.004
        seen = [self.blocker(p) != "self" for p in points]
        self.points, self.local, self.spot = points[seen], local[chosen][seen], spot[chosen][seen]

    def blocker(self, point):
        """What stands between a point and the lens: "self", another object's name, or None."""
        scene, start = bpy.context.scene, Vector(point)
        graph = bpy.context.evaluated_depsgraph_get()
        line = Vector(self.eye) - start
        direction, left = line.normalized(), line.length
        for _ in range(30):
            hit, where, _, _, obj, _ = scene.ray_cast(graph, start, direction, distance=left)
            if not hit:
                return None
            if not obj.get("see_through"):
                return "self" if obj.parent == self.root else obj.name
            left -= (where - start).length + 0.0015
            start = where + direction * 0.0015
            if left <= 0:
                return None
        return None

    def measure(self):
        bpy.context.view_layer.update()
        self.hidden = np.array([self.blocker(p) is not None for p in self.points])
        return float(self.hidden.mean())

    def size(self):
        """Width and height of the points in sight, at 640 wide."""
        spot = self.spot[~self.hidden] * 640
        return np.ptp(spot, axis=0) if len(spot) > 3 else np.zeros(2)


def with_fuel(rng, col, plan, target, goal):
    """Drop balls in front of the robot until enough of the bumper is behind them."""
    if target.spawn["lift"] or target.spawn["cart"]:
        return False
    outlines = [p for p in plan.polys if not any(p is low for low in plan.space.low)]
    settler = fuel.Settler(rng, [*outlines, *layout.solid(), *layout.curbs()], [])
    settler.points = plan.space.fuel.copy()
    mesh, made = bpy.data.objects["PROTO_fuel"].data, []
    middle = target.points[:, :2].mean(0)
    away = target.eye[:2] - middle
    distance = np.linalg.norm(away)
    away /= distance
    across = np.array((-away[1], away[0]))
    width = np.ptp(target.points[:, :2] @ across)
    ahead = min(0.10 + rng.exponential(0.22), 0.6 * distance)
    centre = middle + away * ahead + across * width * rng.uniform(-0.45, 0.45)
    spread = rng.uniform(0.10, 0.28) * max(width, 0.3)
    share = target.measure()
    for _ in range(48):
        before = len(settler.points)
        settler.drop(centre, spread, int(rng.integers(1, 8)))
        if len(settler.points) == before:
            continue
        obj = bpy.data.objects.new("RND_fuel", mesh)
        obj.matrix_world = Matrix.Translation(settler.points[-1]) @ Euler(rng.uniform(0, 6.28, 3)).to_matrix().to_4x4()
        col.objects.link(obj)
        made.append(obj)
        share = target.measure()
        if share >= goal - 0.03:
            break
    if not match.HIDDEN[0] - 0.02 < share < match.HIDDEN[1] + 0.05:
        for obj in made:
            bpy.data.objects.remove(obj)
        return False
    plan.space.fuel = settler.points
    return True


def with_person(rng, col, plan, target, goal):
    """Someone in the line of sight: beside the field, or anywhere before and after a match."""
    people = arena.People(col, rng)
    spot = target.points[:, :2].mean(0)
    line = spot - target.eye[:2]
    distance = np.linalg.norm(line)
    across = np.array((-line[1], line[0])) / distance
    for _ in range(40):
        along = rng.uniform(0.25, 0.9)
        if not 0.45 < along * distance < distance - 0.3:
            continue
        x, y = target.eye[:2] + line * along + across * rng.normal(0, 0.3)
        feet = match.rectangle(x, y, 0, 0.2, 0.2, 0.2)
        beside = plan.outside(plan.space, feet)
        if not (plan.fits_anywhere(feet, 0.0) and (beside or plan.phase == "setup")):
            continue
        pose = str(rng.choice(("stand", "walk", "hip", "crouch", "kneel", "drive", "bend")))
        person = people.place(pose, x, y, 0, rng.uniform(0, 2 * math.pi), None, True)
        if abs(target.measure() - goal) < 0.14:
            plan.polys.append(feet)
            return True
        bpy.data.objects.remove(person)
    return False


def _bar_cover(local, depth, turn, offset, thick):
    """Which directions a long straight bar hides. `offset` is how far it passes from the lens axis, in metres."""
    flat = local[:, :2] / -local[:, 2:] * depth
    return np.abs(flat @ np.array((-math.sin(turn), math.cos(turn))) - offset) < thick / 2


def _propose(rng, local):
    kind = str(rng.choice(("bar", "wires", "roller", "plate", "ball"), p=(0.42, 0.14, 0.14, 0.16, 0.14)))
    depth = float(rng.uniform(0.10, 0.50))
    if kind == "roller" or kind != "ball" and rng.random() < 0.35:
        turn = rng.normal(0, 0.06)
    else:
        turn = rng.normal(math.pi / 2, 0.10) if rng.random() < 0.6 else rng.uniform(0, math.pi)
    thick = {"bar": rng.choice((0.0127, 0.0254, 0.0254, 0.0381, 0.0508)), "wires": rng.uniform(0.008, 0.035), "roller": rng.uniform(0.03, 0.10), "plate": rng.uniform(0.08, 0.22), "ball": 2 * layout.FUEL_RADIUS}[kind]
    flat = local[:, :2] / -local[:, 2:] * depth
    near = flat[int(rng.integers(len(flat)))] + rng.normal(0, 0.02, 2)
    offset = float(near @ np.array((-math.sin(turn), math.cos(turn)))) + rng.uniform(-0.5, 0.5) * thick
    part = {"kind": kind, "depth": depth, "turn": float(turn), "offset": offset, "thick": float(thick)}
    if kind == "ball":
        part["depth"] = depth = float(rng.uniform(0.28, 0.7))
        ray = local[int(rng.integers(len(local)))]
        part["at"] = ray / -ray[2] * depth + (*rng.normal(0, 0.05, 2), 0)
    return part


def _cover(part, local):
    if part["kind"] != "ball":
        return _bar_cover(local, part["depth"], part["turn"], part["offset"], part["thick"])
    rays = local / np.linalg.norm(local, axis=1)[:, None]
    along = rays @ part["at"]
    return np.linalg.norm(part["at"] - rays * along[:, None], axis=1) < layout.FUEL_RADIUS


def _build(mb, rng, part):
    depth, thick = part["depth"], part["thick"]
    c, s = math.cos(part["turn"]), math.sin(part["turn"])
    foot = np.array((-s * part["offset"], c * part["offset"], -depth))
    along = np.array((c, s, 0))
    a, b = foot - 0.9 * along, foot + 0.9 * along
    if part["kind"] == "bar":
        key = str(rng.choice(("holes", "alu", "structure", "black", "truss", "print", "paint_red", "paint_blue"), p=(0.2, 0.2, 0.14, 0.14, 0.12, 0.06, 0.07, 0.07)))
        if rng.random() < 0.25:
            mb.cylinder(key, a, b, thick / 2, 24)
        else:
            mb.beam(key, a, b, thick, float(rng.choice((0.0254, 0.0508))) * 0.5, (0, 0, 1))
        for _ in range(int(rng.integers(0, 4))):
            at = foot + along * rng.uniform(-0.35, 0.35)
            mb.box(str(rng.choice(("black", "print", "white"))), at + (0, 0, 0.008), (thick * 1.25, thick * 1.25, 0.02))
    elif part["kind"] == "wires":
        for _ in range(int(rng.integers(5, 13))):
            shift = np.array((-s, c, 0)) * rng.uniform(-0.45, 0.45) * thick + (0, 0, rng.normal(0, 0.006))
            spine = [foot + shift + along * t + rng.normal(0, 0.003, 3) for t in (-0.7, -0.35, -0.12, 0.0, 0.12, 0.35, 0.7)]
            mb.tube(str(rng.choice(extras.WIRES)), spine, rng.uniform(0.0015, 0.0035), 8, 6)
    elif part["kind"] == "roller":
        roller(mb, a, b, str(rng.choice(("wheel_a", "wheel_b"))), thick / 2, int(rng.integers(14, 34)))
    elif part["kind"] == "plate":
        mb.beam(str(rng.choice(("panel", "black", "alu", "wood", "print", "truss"))), a, b, thick, 0.005, (0, 0, 1))
        for t in np.arange(-0.8, 0.8, rng.uniform(0.06, 0.14)):
            for side in (-0.42, 0.42):
                at = foot + along * t + np.array((-s, c, 0)) * side * thick
                mb.cylinder("steel", at, at + (0, 0, 0.006), 0.004, 10)


def _ball(part, col):
    """FUEL riding in front of the lens, in the camera robot's hopper or intake."""
    obj = bpy.data.objects.new("RND_own_fuel", bpy.data.objects["PROTO_fuel"].data)
    obj.parent = bpy.context.scene.camera
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.location = part["at"]
    col.objects.link(obj)


def with_own_parts(rng, col, plan, target, goal):
    """A bar, wires, roller, plate or held FUEL of the camera robot, placed to cross the bumper."""
    if (target.local[:, 2] > -0.2).any():
        return False
    already = target.hidden.copy()
    best = []
    for _ in range(500):
        part = _propose(rng, target.local)
        miss = abs((_cover(part, target.local) | already).mean() - goal)
        if miss < 0.06:
            best.append(part)
        if len(best) == 6:
            break
    if not best:
        return False
    part = best[int(rng.integers(len(best)))]
    if part["kind"] == "ball":
        _ball(part, col)
        return part["kind"]
    mb = MeshBuilder()
    _build(mb, rng, part)
    palette = materials.robot_palette("RND_own", rng) | extras.own_paint(rng)
    extras.finish_own(mb, "RND_own_bar", palette, col)
    return part["kind"]


MEANS = {"fuel": with_fuel, "person": with_person, "own": with_own_parts}


def arrange(seed, plan, info, robots):
    """Make sure one bumper is hidden as the plan asks. Returns what was done, for the frame's record."""
    rng = np.random.default_rng([seed, 62])
    col = bpy.data.collections["RND"]
    if plan.empty:
        count = int(rng.integers(2, 8)) if plan.phase == "setup" or plan.view == "queue" else 0
        return {"empty": True, "lookalikes": clutter.scatter(rng, col, plan, info["camera"], count, 0.2, 3.5)}
    if not plan.hide:
        return None
    bpy.context.view_layer.update()
    floor = bpy.context.scene.render.border_min_y if bpy.context.scene.render.use_border else 0.0
    clear, already = [], None
    for robot, spawn in zip(robots, info["robots"]):
        if not robot["bumpers"]:
            continue
        target = Target(rng, robot, spawn, info["camera"], floor)
        if len(target.points) < 25:
            continue
        share = target.measure()
        if (target.size() < MIN_SIZE).any():
            continue
        if match.HIDDEN[0] <= share <= match.HIDDEN[1]:
            already = {"wanted": plan.hide, "goal": plan.goal, "by": "poses", "robot": robot["robot_id"], "rays": share}
        if share < PLAIN_VIEW:
            clear.append(target)
    # The field and other robots hide bumpers by themselves often enough; leave room for the rarer means.
    if already and (plan.hide not in MEANS or rng.random() < 0.3):
        return already
    order = [plan.hide] if plan.hide in MEANS else []
    if not already:
        order += [str(k) for k in rng.permutation(list(MEANS)) if k not in order]
    rng.shuffle(clear)
    for means in order:
        for target in clear[:2]:
            target.measure()
            done = MEANS[means](rng, col, plan, target, plan.goal)
            if done:
                return {"wanted": plan.hide, "goal": plan.goal, "by": means, "part": done, "robot": target.root["robot_id"], "rays": target.measure()}
    return already or {"wanted": plan.hide, "goal": plan.goal, "by": None}
