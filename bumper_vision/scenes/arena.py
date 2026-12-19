"""Randomized venue around the field: hall or photographed backdrop, lights, crowd, props, banners.

Everything is created inside the collection passed as `col`, so randomize.clear() can remove it.
"""

import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

import field_materials as M

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "data/assets/polyhaven/tex"
HDRI = ROOT / "data/assets/polyhaven/hdri"
PEOPLE = ROOT / "data/field/people.blend"

BUMPERLIKE = {
    "red": [(0.42, 0.010, 0.014), (0.55, 0.02, 0.02), (0.30, 0.008, 0.02), (0.50, 0.03, 0.03)],
    "blue": [(0.008, 0.035, 0.30), (0.012, 0.09, 0.48), (0.01, 0.02, 0.14), (0.03, 0.16, 0.55)],
}
NEUTRAL = [(0.012, 0.012, 0.014), (0.05, 0.05, 0.055), (0.45, 0.45, 0.45), (0.75, 0.75, 0.75), (0.02, 0.025, 0.05)]
BRIGHT = [(0.28, 0.58, 0.04), (0.55, 0.36, 0.03), (0.50, 0.13, 0.02), (0.09, 0.02, 0.15), (0.015, 0.12, 0.05), (0.03, 0.20, 0.22)]
TROUSERS = [(0.015, 0.015, 0.02), (0.015, 0.015, 0.02), (0.02, 0.035, 0.09), (0.05, 0.08, 0.17), (0.22, 0.30, 0.42), (0.24, 0.18, 0.10), (0.10, 0.10, 0.10)]
SKINS = [(0.60, 0.36, 0.26), (0.48, 0.28, 0.18), (0.33, 0.18, 0.11), (0.16, 0.08, 0.05), (0.08, 0.04, 0.03)]
HAIRS = [(0.012, 0.010, 0.009), (0.03, 0.018, 0.012), (0.10, 0.055, 0.025), (0.35, 0.24, 0.11), (0.22, 0.21, 0.20)]
SHOES = [(0.75, 0.74, 0.70), (0.02, 0.02, 0.022), (0.02, 0.02, 0.022), (0.12, 0.12, 0.13), (0.05, 0.08, 0.2), (0.35, 0.05, 0.04)]
INKS = [(0.8, 0.8, 0.8), (0.8, 0.8, 0.8), (0.02, 0.02, 0.02), (0.75, 0.5, 0.05), (0.35, 0.36, 0.38)]
WORDS = ["ROBOTICS", "GO TEAM", "WELCOME", "HOME", "VISITORS", "STEM", "REGIONAL", "EAGLES", "WILDCATS", "PIT", "QUEUE"]


def pick(rng, options):
    return options[int(rng.integers(len(options)))]


def alliance_color(rng):
    return pick(rng, BUMPERLIKE["red" if rng.random() < 0.5 else "blue"])


def shirt_color(rng, biased=0.33):
    roll = rng.random()
    if roll < biased:
        return alliance_color(rng)
    return pick(rng, NEUTRAL if roll < biased + (1 - biased) * 0.75 else BRIGHT)


class Boxes:
    """Accumulates boxes into one mesh."""

    CORNERS = np.array([(x, y, z) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
    QUADS = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]

    def __init__(self):
        self.verts, self.faces, self.slots = [], [], []

    def add(self, center, size, slot=0, yaw=0.0):
        co = self.CORNERS * np.array(size)
        c, s = math.cos(yaw), math.sin(yaw)
        co = co @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + np.array(center)
        offset = len(self.verts)
        self.verts += co.tolist()
        self.faces += [tuple(i + offset for i in q) for q in self.QUADS]
        self.slots += [slot] * 6
        return self

    def build(self, name, mats, col, bevel=0.0):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(self.verts, [], self.faces)
        for m in mats:
            mesh.materials.append(m)
        mesh.polygons.foreach_set("material_index", self.slots)
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        col.objects.link(obj)
        if bevel:
            mod = obj.modifiers.new("bevel", "BEVEL")
            mod.width, mod.segments, mod.limit_method = bevel, 2, "ANGLE"
        return obj


def blocked(taken, x, y, radius):
    """Whether something of this radius at (x, y) would stand in a spot (x, y, r) already given away."""
    return any(math.hypot(x - cx, y - cy) < radius + 0.9 * r for cx, cy, r in taken)


class People:
    """Places instances of the people library, skipping anyone who would stand in a spot listed in `avoid`."""

    def __init__(self, col, rng, avoid=()):
        self.col, self.rng, self.avoid = col, rng, avoid
        names = [n for n in bpy.data.meshes.keys() if n.startswith("P_")]
        if not names:
            with bpy.data.libraries.load(str(PEOPLE), link=False) as (src, dst):
                dst.meshes = [n for n in src.meshes if n.startswith("P_")]
            for mesh in dst.meshes:
                mesh.use_fake_user = True
        self.meshes = [m for m in bpy.data.meshes if m.name.startswith("P_")]

    def place(self, pose, x, y, z=0.0, yaw=0.0, shirt=None, detail=False, stripes=False):
        rng = self.rng
        if z < 0.1 and blocked(self.avoid, x, y, 0.22):
            return None
        options = [m for m in self.meshes if m.name.startswith(f"P_{pose}_") and m.name.endswith("_lo") != detail]
        obj = bpy.data.objects.new("RND_person", pick(rng, options))
        obj.location = (x, y, z)
        obj.rotation_euler = (0, 0, yaw)
        s = float(rng.normal(1.0, 0.035))
        wide = float(rng.uniform(0.97, 1.12))
        obj.scale = (s * wide, s * wide, s)
        obj.color = (*(shirt or shirt_color(rng)), 1.0)
        obj["trouser"], obj["skin"], obj["hair"] = pick(rng, TROUSERS), pick(rng, SKINS), pick(rng, HAIRS)
        obj["stripes"] = 1.0 if stripes else 0.0
        obj["shoe"] = pick(rng, SHOES)
        obj["print"] = 1.0 if rng.random() < 0.55 and not stripes else 0.0
        obj["ink"] = pick(rng, INKS)
        obj["open"] = 1.0 if rng.random() < 0.15 and not stripes else 0.0
        obj["inner"] = shirt_color(rng)
        self.col.objects.link(obj)
        return obj


def text(name, body, size, material, matrix, col):
    curve = bpy.data.curves.new(name, "FONT")
    curve.body, curve.size = body, size
    curve.align_x, curve.align_y = "CENTER", "CENTER"
    curve.offset = size * 0.02
    curve.materials.append(material)
    obj = bpy.data.objects.new(name, curve)
    obj.matrix_world = matrix
    col.objects.link(obj)
    return obj


def facing(x, y, z, yaw):
    """Matrix for a text or panel whose front faces along `yaw`."""
    return Matrix.Translation((x, y, z)) @ Matrix.Rotation(yaw + math.pi / 2, 4, "Z") @ Matrix.Rotation(math.pi / 2, 4, "X")


def panel(name, width, height, material, matrix, col):
    mesh = bpy.data.meshes.new(name)
    w, h = width / 2, height / 2
    mesh.from_pydata([(-w, -h, 0), (w, -h, 0), (w, h, 0), (-w, h, 0)], [], [(0, 1, 2, 3)])
    uv = mesh.uv_layers.new(name="uv")
    for loop, co in zip(uv.data, [(0, 0), (1, 0), (1, 1), (0, 1)]):
        loop.uv = co
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    obj.matrix_world = matrix
    col.objects.link(obj)
    return obj


def image_material(name, pixels, emission=0.0):
    h, w = pixels.shape[:2]
    img = bpy.data.images.new(name, w, h)
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = pixels
    img.pixels.foreach_set(rgba[::-1].ravel())
    img.pack()
    mat, n = M.new(name)
    tex = n.add("ShaderNodeTexImage", {"Vector": n.add("ShaderNodeTexCoord").outputs["UV"]}, image=img)
    if emission:
        n.surface(n.add("ShaderNodeEmission", {"Color": tex.outputs["Color"], "Strength": emission}))
    else:
        n.surface(n.principled(Base_Color=tex.outputs["Color"], Roughness=0.7))
    return mat


def soft_noise(rng, h, w, cells):
    small = rng.random((cells, cells * 2, 3))
    ys = np.linspace(0, cells - 1.001, h)
    xs = np.linspace(0, cells * 2 - 1.001, w)
    y0, x0 = ys.astype(int), xs.astype(int)
    fy, fx = (ys - y0)[:, None, None], (xs - x0)[None, :, None]
    top = small[y0][:, x0] * (1 - fx) + small[y0][:, x0 + 1] * fx
    low = small[y0 + 1][:, x0] * (1 - fx) + small[y0 + 1][:, x0 + 1] * fx
    return top * (1 - fy) + low * fy


def video_frame(rng):
    """Fake audience display: score bars over a blurry arena picture."""
    h, w = 180, 320
    px = soft_noise(rng, h, w, 14) * 0.3 + soft_noise(rng, h, w, 40) * 0.3
    px = px.mean(2, keepdims=True) + 0.25 * (px - px.mean(2, keepdims=True))
    px[h // 2 :] *= np.array([0.5, 0.52, 0.5])
    for _ in range(14):
        y, x = int(rng.integers(h // 2, h - 14)), int(rng.integers(0, w - 24))
        px[y : y + int(rng.integers(4, 12)), x : x + int(rng.integers(8, 24))] = alliance_color(rng)
    bar = int(rng.integers(22, 44))
    left, right = BUMPERLIKE["red"][1], BUMPERLIKE["blue"][1]
    if rng.random() < 0.5:
        left, right = right, left
    px[:bar, : w // 2 - 20], px[:bar, w // 2 + 20 :] = left, right
    px[:bar, w // 2 - 20 : w // 2 + 20] = 0.9
    for x in (w // 4, 3 * w // 4):
        px[6 : bar - 6, x - 12 : x + 12 : 5] = 0.95
    if rng.random() < 0.3:
        px[:, : w // 2], px[:, w // 2 :] = left, right
        px[60:120:6, 40:120] = 0.9
        px[60:120:6, 200:280] = 0.9
    return np.clip(px, 0, 1)


def banner_frame(rng):
    h, w = 96, 160
    base = np.array(shirt_color(rng, 0.6))
    px = np.tile(base, (h, w, 1))
    other = np.array(pick(rng, NEUTRAL + BRIGHT))
    kind = rng.integers(4)
    yy, xx = np.mgrid[0:h, 0:w]
    if kind == 0:
        px[(yy + xx) % 48 < 12] = other
    elif kind == 1:
        px[(xx - w / 2) ** 2 + (yy - h / 2) ** 2 < 900] = other
    elif kind == 2:
        px[h // 3 : 2 * h // 3] = other
    px[-14:-8, 12:-12] = 0.8
    return px


def hall(rng, col, field):
    """Closed gym or event hall with floor, walls, ceiling and structure."""
    L, W = field["length"], field["width"]
    x0, x1 = -rng.uniform(5.5, 14), L + rng.uniform(5.5, 14)
    y0, y1 = -rng.uniform(4.0, 13), W + rng.uniform(4.0, 13)
    H = rng.uniform(5.5, 12)
    dark = rng.random() < 0.15
    cx, cy, sx, sy = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0

    floor_kind = pick(rng, ["wood_floor", "laminate_floor_02", "laminate_floor_02", "concrete_floor_02", "plain"])
    if floor_kind == "plain":
        floor = M.solid("RND_floor", pick(rng, [(0.25, 0.23, 0.2), (0.14, 0.14, 0.15), (0.35, 0.36, 0.37)]), 0.35)
    else:
        warm = (1.0, 0.82, 0.6) if floor_kind.startswith("laminate") else (1, 1, 1)
        floor = M.textured("RND_floor", TEX / f"{floor_kind}_diff.jpg", 3.0, float(rng.uniform(0.2, 0.5)), warm)
    Boxes().add((cx, cy, -0.056), (sx, sy, 0.1)).build("RND_floor", [floor], col)

    shade = 0.12 if dark else rng.uniform(0.55, 0.95)
    tint = np.array(pick(rng, [(0.85, 0.83, 0.78), (0.80, 0.82, 0.85), (0.78, 0.70, 0.58), (0.9, 0.9, 0.9)])) * shade
    surface = pick(rng, ["paint", "whitewashed_brick", "factory_wall"])
    walls = []
    for axes in ("XZ", "YZ"):
        if surface == "paint":
            walls.append(M.solid(f"RND_wall_{axes}", tuple(tint * 0.7), 0.7))
        else:
            walls.append(M.textured(f"RND_wall_{axes}", TEX / f"{surface}_diff.jpg", 3.0, 0.8, tuple(tint), axes, surface == "factory_wall"))
    t = 0.2
    Boxes().add((cx, y0 - t / 2, H / 2), (sx, t, H)).add((cx, y1 + t / 2, H / 2), (sx, t, H)).build("RND_wall", [walls[0]], col)
    Boxes().add((x0 - t / 2, cy, H / 2), (t, sy, H)).add((x1 + t / 2, cy, H / 2), (t, sy, H)).build("RND_wall", [walls[1]], col)

    stripe = M.solid("RND_stripe", shirt_color(rng, 0.6), 0.6)
    pads = M.solid("RND_pads", shirt_color(rng, 0.7), 0.45)
    boxes = Boxes()
    if rng.random() < 0.6:
        z, h = rng.uniform(2.2, H - 1.5), rng.uniform(0.2, 0.9)
        for y in (y0 + 0.02, y1 - 0.02):
            boxes.add((cx, y, z), (sx, 0.03, h), 0)
        for x in (x0 + 0.02, x1 - 0.02):
            boxes.add((x, cy, z), (0.03, sy, h), 0)
    if rng.random() < 0.5:
        for x in (x0 + 0.06, x1 - 0.06):
            for y in np.arange(y0 + 0.7, y1 - 0.7, 0.64):
                boxes.add((x, y, 1.05), (0.07, 0.61, 1.8), 1)
    if boxes.verts:
        boxes.build("RND_wall_trim", [stripe, pads], col, 0.02)

    ceiling_shade = 0.05 if dark else rng.uniform(0.25, 0.85)
    ceiling_tint = np.array(pick(rng, [(1, 1, 1), (0.95, 0.80, 0.60), (0.9, 0.92, 1.0)])) * ceiling_shade
    ceiling = M.solid("RND_ceiling", tuple(ceiling_tint * 0.8), 0.85)
    Boxes().add((cx, cy, H + 0.1), (sx, sy, 0.2)).build("RND_ceiling", [ceiling], col)
    beam = M.solid("RND_beam", pick(rng, [(0.5, 0.5, 0.48), (0.12, 0.06, 0.03), (0.25, 0.27, 0.3), (0.02, 0.02, 0.02)]), 0.6)
    beams = Boxes()
    depth = rng.uniform(0.25, 0.9)
    trussed = rng.random() < 0.5
    for x in np.arange(x0 + 2, x1 - 1, rng.uniform(3.5, 7)):
        if trussed:
            for z in (H - 0.1, H - depth):
                beams.add((x, cy, z), (0.1, sy, 0.1))
            for y in np.arange(y0 + 0.4, y1, 1.1):
                beams.add((x, y, H - depth / 2), (0.05, 0.05, depth))
        else:
            beams.add((x, cy, H - depth / 2), (0.28, sy, depth))
    if trussed:
        for y in np.arange(y0 + 2, y1, 4):
            beams.add((cx, y, H - depth - 0.05), (sx, 0.07, 0.07))
    beams.build("RND_beams", [beam], col)
    return {"x0": x0, "x1": x1, "y0": y0, "y1": y1, "height": H, "dark": dark, "light_z": H - depth - 0.05, "floor": floor_kind, "walls": surface}


def kelvin(rng):
    warm = np.array((1.0, 0.80, 0.58))
    cool = np.array((0.80, 0.91, 1.0))
    t = rng.beta(2.5, 2.0)
    return tuple(float(c) for c in warm * (1 - t) + cool * t)


def area_light(name, color, power, size, location, matrix, col, spread=math.pi, visible=True):
    light = bpy.data.lights.new(name, "AREA")
    light.shape, light.size, light.size_y = "RECTANGLE", size[0], size[1]
    light.color, light.energy, light.spread = color, power, spread
    obj = bpy.data.objects.new(name, light)
    obj.matrix_world = Matrix.Translation(location) @ matrix
    obj.visible_camera = visible
    col.objects.link(obj)
    return obj


def house_lights(rng, col, box, field):
    """Grid of ceiling fixtures, optional windows and coloured stage light."""
    info = {"kind": pick(rng, ["troffer", "highbay", "strip"])}
    size = {"troffer": (1.2, 0.6), "highbay": (0.45, 0.45), "strip": (2.4, 0.18)}[info["kind"]]
    step = rng.uniform(2.6, 4.8)
    color = kelvin(rng)
    xs = np.arange(box["x0"] + step / 2, box["x1"], step)
    ys = np.arange(box["y0"] + step / 2, box["y1"], step)
    total = rng.uniform(22, 34) * (box["x1"] - box["x0"]) * (box["y1"] - box["y0"])
    power = total / (len(xs) * len(ys))
    identity = Matrix.Identity(4)
    off = rng.uniform(0, 0.12)
    for x in xs:
        for y in ys:
            if rng.random() > off:
                area_light("RND_lamp", color, power * rng.uniform(0.85, 1.15), size, (x, y, box["light_z"]), identity, col)
    info["fixtures"] = len(xs) * len(ys)
    if not box["dark"] and rng.random() < 0.35:
        side = pick(rng, [-1, 1])
        y = box["y1"] - 0.03 if side > 0 else box["y0"] + 0.03
        turn = Matrix.Rotation(math.radians(90 if side < 0 else -90), 4, "X")
        z = box["height"] * rng.uniform(0.6, 0.78)
        for x in np.arange(box["x0"] + 2, box["x1"] - 1, rng.uniform(2.5, 5)):
            area_light("RND_window", (0.78, 0.89, 1.0), rng.uniform(80, 300), (1.6, 1.1), (x, y, z), turn, col)
        info["windows"] = side
    if box["dark"] or rng.random() < 0.2:
        for _ in range(int(rng.integers(2, 6))):
            hue = pick(rng, [(0.1, 0.2, 1.0), (1.0, 0.05, 0.08), (0.6, 0.1, 1.0), (1.0, 0.85, 0.7)])
            loc = (rng.uniform(0, field["length"]), pick(rng, [-2.5, field["width"] + 2.5]), rng.uniform(3, min(5, box["light_z"])))
            aim = Matrix.Rotation(math.radians(40) * (1 if loc[1] < 0 else -1), 4, "X")
            area_light("RND_stage", hue, rng.uniform(150, 500), (0.3, 0.3), loc, aim, col, math.radians(70))
        info["stage"] = True
    return info


def photo_backdrop(rng, col, field, scene):
    name = pick(rng, sorted(p.stem for p in HDRI.glob("*.hdr")))
    world = scene.world
    nodes = world.node_tree.nodes
    image = nodes["env"].image = bpy.data.images.load(str(HDRI / f"{name}.hdr"), check_existing=True)
    pixels = np.empty(image.size[0] * image.size[1] * 4, np.float32)
    image.pixels.foreach_get(pixels)
    typical = float(np.median(pixels.reshape(-1, 4)[:, :3].mean(1)))
    nodes["env_map"].inputs["Rotation"].default_value = (0, 0, float(rng.uniform(0, 2 * math.pi)))
    nodes["env_mix"].inputs["Fac"].default_value = 1.0
    nodes["env_bg"].inputs["Strength"].default_value = rng.uniform(0.6, 1.3) / max(typical, 1e-3)
    cx, cy = field["length"] / 2, field["width"] / 2
    color, power = kelvin(rng), rng.uniform(250, 600)
    for x in np.linspace(1.5, field["length"] - 1.5, 5):
        for y in (1.5, field["width"] - 1.5):
            area_light("RND_lamp", color, power, (1.0, 0.6), (x, y, 6.5), Matrix.Identity(4), col, visible=False)
    tint = pick(rng, [(0.22, 0.21, 0.20), (0.12, 0.12, 0.13), (0.30, 0.24, 0.17)])
    Boxes().add((cx, cy, -0.056), (44, 34, 0.1)).build("RND_floor", [M.solid("RND_floor", tint, 0.4)], col)
    return {"hdri": name, "x0": -8.0, "x1": field["length"] + 8, "y0": -7.0, "y1": field["width"] + 7, "height": 7.0, "dark": False}


def bleachers(rng, col, people, box, field):
    """Tiered seating with a crowd on one or both long sides, and sometimes an end."""
    L, W = field["length"], field["width"]
    sides = [s for s in ("y+", "y-", "x+", "x-") if rng.random() < {"y": 0.75, "x": 0.3}[s[0]]]
    seat_color = pick(rng, [(0.40, 0.22, 0.08), (0.35, 0.33, 0.30), (0.05, 0.05, 0.06), alliance_color(rng)])
    seat = M.solid("RND_seat", seat_color, 0.45)
    frame = M.solid("RND_riser", pick(rng, [(0.02, 0.02, 0.02), (0.2, 0.2, 0.2), (0.35, 0.2, 0.08)]), 0.7)
    seated = 0
    for side in sides:
        along_x = side[0] == "y"
        if along_x:
            room = box["y1"] - W if side == "y+" else -box["y0"]
            a0, a1 = max(box["x0"] + 1, rng.uniform(-3, 3)), min(box["x1"] - 1, L + rng.uniform(-3, 3))
        else:
            room = box["x1"] - L if side == "x+" else -box["x0"]
            a0, a1 = max(box["y0"] + 0.5, -2), min(box["y1"] - 0.5, W + 2)
        start = rng.uniform(2.2, 3.6) + (1.0 if not along_x else 0.0)
        rows = int(min((room - start) / 0.72, rng.integers(4, 13), (box["height"] - 2.4) / 0.38))
        if rows < 2:
            continue
        density = rng.beta(3, 1.8)
        structure = Boxes()

        def put(a, d):
            if along_x:
                return (a, W + d) if side == "y+" else (a, -d)
            return (L + d, a) if side == "x+" else (-d, a)

        yaw = {"y+": -math.pi / 2, "y-": math.pi / 2, "x+": math.pi, "x-": 0.0}[side]
        mid, span = (a0 + a1) / 2, a1 - a0
        section = [shirt_color(rng) for _ in range(40)]
        for r in range(rows):
            d, z = start + r * 0.72, 0.38 * r
            for depth, height, thick, offset, slot in ((0.72, z + 0.02, 0.04, 0.0, 1), (0.30, z + 0.42, 0.05, 0.16, 0)):
                x, y = put(mid, d + offset)
                structure.add((x, y, height), (span, depth, thick) if along_x else (depth, span, thick), slot)
            x, y = put(mid, d - 0.36)
            structure.add((x, y, z - 0.17), (span, 0.02, 0.40) if along_x else (0.02, span, 0.40), 1)
            for a in np.arange(a0 + 0.3, a1 - 0.2, 0.56):
                if rng.random() < density and seated < 420:
                    x, y = put(a + rng.normal(0, 0.05), d + 0.02)
                    group = section[int((a - a0) // 3.5) % 40]
                    shirt = group if rng.random() < 0.6 else None
                    standing = rng.random() < 0.06
                    people.place("stand" if standing else "sit", x, y, z + 0.04, yaw + rng.normal(0, 0.25), shirt)
                    seated += 1
        structure.build("RND_bleachers", [seat, frame], col)
    return {"sides": sides, "seated": seated}


def staff(rng, col, people, field, box):
    """Drivers behind the glass, human players, referees and volunteers beside the field."""
    L, W = field["length"], field["width"]
    for end, x_sign in ((0.0, -1), (L, 1)):
        yaw = 0.0 if x_sign < 0 else math.pi
        for station in (-1, 0, 1):
            shirt = shirt_color(rng)
            for slot in range(int(rng.integers(0, 5))):
                y = W / 2 + station * 1.83 + (slot - 1.5) * 0.45 + rng.normal(0, 0.05)
                x = end + x_sign * (rng.uniform(0.65, 0.9) + 0.5 * (slot % 2))
                people.place("drive" if slot % 2 == 0 else pick(rng, ["stand", "hip", "wave"]), x, y, 0, yaw + rng.normal(0, 0.25), shirt, True)
        for corner in (-1, 1):
            if rng.random() < 0.6:
                x = end + x_sign * rng.uniform(0.15, 0.6)
                y = W / 2 + corner * (W / 2 + rng.uniform(-0.1, 0.4))
                people.place(pick(rng, ["stand", "walk", "drive"]), x, y, 0, math.atan2(W / 2 - y, L / 2 - x) + rng.normal(0, 0.4), None, True)
    volunteer = shirt_color(rng, 0.75)
    for _ in range(int(rng.integers(4, 20))):
        side = pick(rng, [-1, 1])
        y = W + rng.uniform(0.7, 2.0) if side > 0 else -rng.uniform(0.7, 2.0)
        x = rng.uniform(-1, L + 1)
        referee = rng.random() < 0.25
        pose = pick(rng, ["stand", "stand", "hip", "walk", "wave", "drive", "crouch"])
        people.place(pose, x, y, 0, -side * math.pi / 2 + rng.normal(0, 0.9), volunteer if rng.random() < 0.6 else None, True, referee)


def prop(rng, col, kind, x, y, yaw, color):
    """One red, blue or neutral object that is not a bumper."""
    main = M.solid(f"RND_prop_{len(bpy.data.materials)}", color, float(rng.uniform(0.35, 0.8)), variation=0.25)
    black = bpy.data.materials["black"]
    white = bpy.data.materials["white_plastic"]
    metal = bpy.data.materials["steel"]
    b = Boxes()
    if kind == "totes":
        for i in range(int(rng.integers(1, 6))):
            b.add((0, 0, 0.17 + i * 0.33), (0.56, 0.40, 0.27), 0).add((0, 0, 0.32 + i * 0.33), (0.58, 0.42, 0.05), 1)
            b.add((0.285, 0, 0.2 + i * 0.33), (0.02, 0.16, 0.06), 1)
    elif kind == "mats":
        for i in range(int(rng.integers(1, 5))):
            b.add((rng.normal(0, 0.03), 0, 0.05 + i * 0.1), (0.95, 1.8, 0.09), 0)
    elif kind == "cooler":
        b.add((0, 0, 0.19), (0.38, 0.62, 0.36), 0).add((0, 0, 0.40), (0.40, 0.64, 0.07), 2)
    elif kind == "bin":
        b.add((0, 0, 0.33), (0.40, 0.32, 0.66), 0).add((0, 0, 0.69), (0.43, 0.35, 0.06), 0).add((0, 0, 0.725), (0.2, 0.1, 0.01), 1)
    elif kind == "chair":
        b.add((0, 0, 0.45), (0.42, 0.44, 0.05), 0).add((-0.21, 0, 0.72), (0.04, 0.44, 0.34), 0)
        for sx in (-0.19, 0.19):
            for sy in (-0.2, 0.2):
                b.add((sx, sy, 0.22), (0.025, 0.025, 0.44), 3)
    elif kind == "table":
        b.add((0, 0, 0.74), (0.78, 1.85, 0.03), 0).add((0.39, 0, 0.40), (0.015, 1.85, 0.68), 0).add((-0.39, 0, 0.40), (0.015, 1.85, 0.68), 0)
        b.add((0, 0.3, 0.86), (0.25, 0.36, 0.22), 1)
    elif kind == "sign":
        b.add((0, 0, 0.35), (0.04, 0.95, 0.62), 0)
    elif kind == "backpack":
        b.add((0, 0, 0.23), (0.2, 0.32, 0.46), 0).add((0.12, 0, 0.16), (0.08, 0.26, 0.24), 0)
    elif kind == "case":
        b.add((0, 0, 0.45), (0.75, 1.1, 0.8), 1).add((0, 0, 0.62), (0.765, 1.115, 0.03), 3).add((0, 0, 0.05), (0.765, 1.115, 0.03), 3)
        b.add((0.38, 0.1, 0.4), (0.01, 0.4, 0.2), 0)
    elif kind == "cart":
        b.add((0, 0, 0.18), (0.75, 1.1, 0.06), 3).add((0, 0.1, 0.36), (0.6, 0.8, 0.3), 0).add((0, -0.56, 0.6), (0.6, 0.03, 0.85), 3)
    obj = b.build(f"RND_prop_{kind}", [main, black, white, metal], col, 0.012)
    obj.matrix_world = Matrix.Translation((x, y, 0)) @ Matrix.Rotation(yaw, 4, "Z")
    if kind in ("sign", "mats", "table") and rng.random() < 0.7:
        body = str(rng.integers(1, 10999)) if rng.random() < 0.65 else pick(rng, WORDS)
        height, forward = {"sign": (0.36, 0.025), "mats": (0.06, 0.48), "table": (0.42, 0.40)}[kind]
        size = {"sign": 0.26, "mats": 0.08, "table": 0.3}[kind] * min(1.0, 5 / len(body))
        offset = Matrix.Rotation(yaw, 4, "Z") @ Matrix.Translation((forward, 0, height))
        p = offset.translation
        text("RND_prop_text", body, size, white, facing(x + p.x, y + p.y, p.z, yaw), col)
    return obj


PROPS = ["totes", "mats", "cooler", "bin", "chair", "table", "sign", "backpack", "case", "cart"]


def surroundings(rng, col, field, taken=()):
    L, W = field["length"], field["width"]
    count = int(rng.integers(6, 26))
    for _ in range(count):
        kind = pick(rng, PROPS)
        gap = rng.uniform(0.9, 2.4)
        if rng.random() < 0.7:
            side = pick(rng, [-1, 1])
            x, y, yaw = rng.uniform(0, L), (W + gap if side > 0 else -gap), -side * math.pi / 2
        else:
            side = pick(rng, [-1, 1])
            x, y, yaw = (L + gap + 1.2 if side > 0 else -gap - 1.2), rng.uniform(0, W), math.pi if side > 0 else 0.0
        color = alliance_color(rng) if rng.random() < 0.8 else pick(rng, NEUTRAL + BRIGHT)
        if blocked(taken, x, y, 0.6):
            continue
        prop(rng, col, kind, x, y, yaw + rng.normal(0, 0.35), color)
    if rng.random() < 0.4:
        color = alliance_color(rng)
        side = pick(rng, [-1, 1])
        y = W + 2.0 if side > 0 else -2.0
        for i in range(int(rng.integers(5, 18))):
            if blocked(taken, 2 + i * 0.62, y, 0.3):
                continue
            prop(rng, col, "chair", 2 + i * 0.62, y, -side * math.pi / 2 + rng.normal(0, 0.06), color)
    return count


def dressing(rng, col, box, field):
    """Drape, video screen, banners, and the lit signs on the driver stations."""
    L, W = field["length"], field["width"]
    info = {"screen": False, "banners": 0}
    for end, x_sign in ((0.0, -1), (L, 1)):
        yaw = 0.0 if x_sign < 0 else math.pi
        depth = min(rng.uniform(2.2, 4.0), (box["x1"] - L if x_sign > 0 else -box["x0"]) - 0.4)
        x = end + x_sign * depth
        width, height = rng.uniform(5, 12), min(rng.uniform(2.4, 4.5), box["height"] - 0.3)
        if rng.random() < 0.6:
            drape = M.solid("RND_drape", pick(rng, [(0.008, 0.008, 0.009), (0.008, 0.008, 0.009), (0.01, 0.015, 0.06)]), 0.95)
            folds = Boxes()
            for y in np.arange(W / 2 - width / 2, W / 2 + width / 2, 0.22):
                folds.add((x + x_sign * 0.1, y, height / 2), (0.09, 0.16, height), 0, 0.5)
            folds.build("RND_drape", [drape], col)
        if rng.random() < 0.6 and height > 3:
            screen = image_material("RND_screen", video_frame(rng), float(rng.uniform(3, 9)))
            w = rng.uniform(2.4, 4.4)
            panel("RND_screen", w, w * 9 / 16, screen, facing(x - x_sign * 0.12, W / 2 + rng.uniform(-1.5, 1.5), max(2.0, height - w * 9 / 32), yaw), col)
            info["screen"] = True
        for _ in range(int(rng.integers(0, 4))):
            mat = image_material("RND_banner", banner_frame(rng))
            y, z = rng.uniform(-1, W + 1), rng.uniform(1.8, max(2.0, height - 0.5))
            panel("RND_banner", rng.uniform(0.8, 1.8), rng.uniform(0.7, 1.4), mat, facing(x - x_sign * 0.15, y, z, yaw), col)
            info["banners"] += 1
        lit = (1.0, 0.03, 0.03) if x_sign > 0 else (0.03, 0.15, 1.0)
        glow = M.emissive(f"RND_led_{x_sign}", lit, float(rng.uniform(4, 14)))
        housings = Boxes()
        for station in (-1, 0, 1):
            y = W / 2 + station * 1.83
            housings.add((end + x_sign * 0.05, y, 2.08), (0.09, 0.62, 0.17), 0).add((end + x_sign * 0.05, y + 0.75, 2.12), (0.07, 0.07, 0.2), 1)
            text("RND_led_text", str(rng.integers(1, 10999)), 0.19, glow, facing(end, y, 2.08, yaw), col)
        housings.build("RND_station_signs", [bpy.data.materials["black"], glow], col)
    for _ in range(int(rng.integers(0, 10))):
        mat = image_material("RND_banner", banner_frame(rng))
        side = pick(rng, [-1, 1])
        y = box["y1"] - 0.06 if side > 0 else box["y0"] + 0.06
        size = rng.uniform(0.8, 2.2)
        x, z = rng.uniform(box["x0"] + 1, box["x1"] - 1), rng.uniform(2.5, max(2.6, box["height"] - 1))
        panel("RND_banner", size, size * rng.uniform(0.6, 1.5), mat, facing(x, y, z, -side * math.pi / 2), col)
        info["banners"] += 1
    for _ in range(int(rng.integers(0, 6))):
        side = pick(rng, [-1, 1])
        y = W + 0.07 if side > 0 else -0.07
        color = M.solid(f"RND_rail_{len(bpy.data.materials)}", alliance_color(rng), 0.6)
        x, width, height = rng.uniform(1, L - 1), rng.uniform(0.6, 1.6), rng.uniform(0.2, 0.4)
        matrix = facing(x, y, 0.06 + height / 2, -side * math.pi / 2)
        panel("RND_rail_banner", width, height, color, matrix, col)
        body = pick(rng, WORDS) if rng.random() < 0.6 else str(rng.integers(100, 9999))
        text("RND_rail_text", body, min(height * 0.7, 1.4 * width / len(body)), bpy.data.materials["white_plastic"], matrix @ Matrix.Translation((0, 0, 0.004)), col)
    return info


def build(rng, col, field, scene, taken=()):
    """`taken` lists floor circles (x, y, r) beside the field to leave empty."""
    people = People(col, rng, taken)
    info = {}
    if rng.random() < 0.25:
        info["venue"] = "photo"
        box = photo_backdrop(rng, col, field, scene)
        info["backdrop"] = box["hdri"]
        if rng.random() < 0.4:
            info["crowd"] = bleachers(rng, col, people, box, field)
    else:
        info["venue"] = "hall"
        box = hall(rng, col, field)
        info["hall"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in box.items()}
        info["lights"] = house_lights(rng, col, box, field)
        info["crowd"] = bleachers(rng, col, people, box, field)
    staff(rng, col, people, field, box)
    info["props"] = surroundings(rng, col, field, taken)
    info["dressing"] = dressing(rng, col, box, field)
    people.avoid = ()
    return json.loads(json.dumps(info, default=float)), people
