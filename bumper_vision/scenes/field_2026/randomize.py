"""Randomize the 2026 REBUILT scene. Same interface as scenes/randomize.py, which does the shared work.

    from field_2026 import randomize
    bpy.ops.wm.open_mainfile(filepath=str(randomize.FIELD_BLEND))
    info = randomize.setup(seed)

Only what depends on the field is defined here: free space, FUEL, hub lights and driver station signs.
"""

import math
from contextlib import contextmanager

import arena
import bpy
import numpy as np
import randomize as shared
from mathutils import Euler, Matrix
from randomize import COLLECTION, ROBOT_RADIUS, ROOT, SENSOR_MM, auto_expose, clear, render_settings, use_gpu  # noqa: F401

from . import fuel, layout

FIELD_BLEND = ROOT / "data/field_2026/field.blend"
# Range of the carpet_tone node. The carpet in the 2026 training footage is lighter than in 2025.
CARPET_TONE = (0.02, 0.11)


class Space:
    """Free-space test for things standing on the carpet. `polys` is set by a match plan."""

    def __init__(self, field):
        self.L, self.W = field["length"], field["width"]
        self.round = [(x, y, 0.85) for x, y in layout.HUBS.values()]
        self.cages, self.taken, self.polys = [], [], None
        self.solid = [*layout.solid(), *layout.depots()]
        self.low = layout.low()
        self.fuel = np.zeros((0, 3))

    def free(self, x, y, radius, cages=True):
        if not (radius < x < self.L - radius and radius < y < self.W - radius):
            return False
        if any(layout.outside((x, y), poly)[0] < radius for poly in (*self.solid, *self.low)):
            return False
        if len(self.fuel) and np.hypot(*(self.fuel[:, :2] - (x, y)).T).min() < layout.FUEL_RADIUS + min(radius, 0.2):
            return False
        return all(math.hypot(x - cx, y - cy) > radius + r for cx, cy, r in self.taken)

    def take(self, x, y, radius):
        self.taken.append((x, y, radius))

    def occupied(self):
        """Convex polygons and circles that FUEL on the carpet must stay out of."""
        polys = [*layout.solid(), *layout.curbs()]
        circles = self.taken
        if self.polys is not None:
            standing = [p for p in self.polys if not any(p is low for low in self.low)]
            polys += standing
            circles = [c for c in circles if all(layout.outside(c[:2], p)[0] > 0 for p in standing)]
        return polys, circles


def game_pieces(rng, col, space, field):
    points, counts = fuel.scatter(rng, space, field["staged"]["fuel"])
    mesh = bpy.data.objects["PROTO_fuel"].data
    for point in points:
        obj = bpy.data.objects.new("RND_fuel", mesh)
        obj.matrix_world = Matrix.Translation(point) @ Euler(rng.uniform(0, 6.28, 3)).to_matrix().to_4x4()
        col.objects.link(obj)
    space.fuel = points[points[:, 2] < 1.0]
    return counts


def hub_lights(rng):
    """The diffusers around each hub's roof: off, white, or lit in the alliance colour."""
    states = {}
    for alliance, hue in (("red", (1.0, 0.03, 0.02)), ("blue", (0.02, 0.12, 1.0))):
        state = arena.pick(rng, ["off", "white", "alliance", "alliance", "pale"])
        mix = {"off": 1.0, "white": 1.0, "alliance": 0.0, "pale": 0.6}[state]
        glow = bpy.data.materials[f"hub_light_{alliance}"].node_tree.nodes["glow"]
        glow.inputs["Emission Color"].default_value = (*(c * (1 - mix) + mix for c in hue), 1.0)
        glow.inputs["Emission Strength"].default_value = 0.0 if state == "off" else float(rng.uniform(1.0, 5.0))
        states[alliance] = state
    return states


def fix_surroundings(rng, col, scene):
    """Move the shared station signs to this field's stations and clear people out of the outposts."""
    glows = {-1: bpy.data.materials["RND_led_-1"], 1: bpy.data.materials["RND_led_1"]}
    for obj in list(col.objects):
        if obj.name.startswith(("RND_station_signs", "RND_led_text")):
            bpy.data.objects.remove(obj)
        elif obj.name.startswith("RND_person"):
            x, y, _ = obj.location
            for ox, oy in layout.OUTPOSTS.values():
                beyond = -x if ox == 0 else x - layout.LENGTH
                if -0.1 < beyond < 1.25 and abs(y - oy) < 0.9:
                    bpy.data.objects.remove(obj)
                    break
    for alliance, end, sign in (("blue", 0.0, -1), ("red", layout.LENGTH, 1)):
        housings = arena.Boxes()
        for y in layout.STATIONS[alliance]:
            housings.add((end + sign * 0.05, y, 2.08), (0.09, 0.62, 0.17), 0).add((end + sign * 0.05, y + 0.75, 2.12), (0.07, 0.07, 0.2), 1)
            number = str(rng.integers(1, 10999))
            arena.text("RND_led_text", number, 0.19, glows[sign], arena.facing(end, y, 2.08, 0.0 if sign < 0 else math.pi), col)
        housings.build("RND_station_signs", [bpy.data.materials["black"], glows[sign]], col)


@contextmanager
def this_field():
    """Swap the field-specific parts of the shared randomizer, until it takes them as arguments."""
    mine = {"FIELD_BLEND": FIELD_BLEND, "Space": Space, "game_pieces": game_pieces, "set_cages": hub_lights}
    saved = {name: getattr(shared, name) for name in mine}
    vars(shared).update(mine)
    try:
        yield
    finally:
        vars(shared).update(saved)


def vary_lamps(rng, col):
    """Lighting the shared halls lack: strong tints, alliance-coloured wash, uneven lamps and near darkness."""
    kind = str(rng.choice(("as built", "tint", "wash", "uneven", "dim"), p=(0.45, 0.22, 0.13, 0.12, 0.08)))
    lamps = [o for o in col.objects if o.name.startswith("RND_lamp")]
    if kind == "tint":
        tint = arena.pick(rng, [(1.0, 0.62, 0.30), (1.0, 0.72, 0.45), (0.62, 0.80, 1.0), (0.80, 1.0, 0.78), (1.0, 0.80, 0.95)])
        for lamp in lamps:
            lamp.data.color = tint
    elif kind == "uneven":
        axis, cut, left = int(rng.integers(2)), rng.uniform(0.25, 0.75), rng.uniform(0.02, 0.25)
        side = rng.choice((-1, 1))
        for lamp in lamps:
            if side * (lamp.location[axis] - cut * (layout.LENGTH, layout.WIDTH)[axis]) > 0:
                lamp.data.energy *= left
    elif kind in ("wash", "dim"):
        level = rng.uniform(0.08, 0.4) if kind == "wash" else rng.uniform(0.04, 0.12)
        for lamp in lamps:
            lamp.data.energy *= level
        bpy.context.scene.world.node_tree.nodes["env_bg"].inputs["Strength"].default_value *= level
        for side in (-1, 1) if kind == "wash" else ():
            hue = (0.06, 0.15, 1.0) if side < 0 else (1.0, 0.05, 0.05)
            for y in (-1.5, layout.WIDTH + 1.5):
                place = (layout.LENGTH * (0.25 if side < 0 else 0.75), y, 4.6)
                aim = Matrix.Rotation(math.radians(38 if y < 0 else -38), 4, "X")
                arena.area_light("RND_wash", hue, float(rng.uniform(300, 1200)), (0.5, 0.5), place, aim, col, math.radians(110), False)
    return kind


def arrange(seed, plan, info, robots):
    from . import hide

    info["lamps"] = vary_lamps(np.random.default_rng([seed, 63]), bpy.data.collections[COLLECTION])
    return hide.arrange(seed, plan, info, robots)


def setup(seed, lens=None, robots=None, plan=None):
    """As scenes/randomize.setup(). `info` has "hub_lights" instead of "cages"."""
    scene = bpy.context.scene
    if '"season": 2026' not in scene.get("field_meta", ""):
        raise RuntimeError("open data/field_2026/field.blend first")
    with this_field():
        info = shared.setup(seed, lens, robots, plan)
    info["field"], info["hub_lights"] = 2026, info.pop("cages")
    fix_surroundings(np.random.default_rng([seed, 26]), bpy.data.collections[COLLECTION], scene)
    bpy.context.view_layer.update()
    return info
