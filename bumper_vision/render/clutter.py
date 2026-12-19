"""Red, blue and plain things around robots that are not bumpers. None of them is ever labelled.

Runs inside Blender with scenes/ and robots/ on sys.path. Sizes in metres, each thing stands on z = 0 at its origin.
"""

import math

import arena
import bpy
import field_materials as M
import match
import numpy as np
from mathutils import Matrix
from mesh import MeshBuilder, rot

# Linear colours of plastic, cloth and powder coat, kept close to bumper cloth on purpose.
RED = ((0.42, 0.010, 0.014), (0.55, 0.02, 0.02), (0.30, 0.008, 0.02), (0.62, 0.05, 0.03), (0.20, 0.006, 0.010))
BLUE = ((0.008, 0.035, 0.30), (0.012, 0.09, 0.48), (0.01, 0.02, 0.14), (0.03, 0.16, 0.55), (0.02, 0.22, 0.62))
PLAIN = ((0.03, 0.03, 0.033), (0.45, 0.45, 0.45), (0.70, 0.70, 0.68), (0.60, 0.40, 0.02), (0.05, 0.25, 0.06), (0.60, 0.16, 0.02))


def _prism(mb, key, bottom, top, z0, z1):
    """Open-topped or solid box whose sides may taper: half sizes at both ends."""
    (a, b), (c, d) = bottom, top
    verts = [(-a, -b, z0), (a, -b, z0), (a, b, z0), (-a, b, z0), (-c, -d, z1), (c, -d, z1), (c, d, z1), (-c, d, z1)]
    mb.raw(key, verts, [(3, 2, 1, 0), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])


def bin_(mb, rng):
    """Round or square bin with a rim, sometimes lined with a bag."""
    r, h = rng.uniform(0.15, 0.26), rng.uniform(0.35, 0.8)
    if rng.random() < 0.6:
        mb.cylinder("main", (0, 0, 0), (0, 0, h), r * 0.82, 28, r)
        mb.cylinder("main", (0, 0, h - 0.04), (0, 0, h), r * 1.07, 28)
        mb.cylinder("dark", (0, 0, h + 0.001), (0, 0, h + 0.002), r * 0.95, 28)
        if h > 0.5 and rng.random() < 0.6:
            for s in (-1, 1):
                mb.box("second", (0, s * r * 1.05, h * 0.75), (0.12, 0.03, 0.03))
    else:
        _prism(mb, "main", (r * 0.8, r * 0.65), (r, r * 0.8), 0, h)
        mb.box("main", (0, 0, h), (2.1 * r, 1.7 * r, 0.03))
        mb.box("dark", (0, 0, h + 0.016), (1.8 * r, 1.4 * r, 0.002))


def tote(mb, rng):
    for i in range(int(rng.integers(1, 5))):
        z, key = i * 0.31, "main" if rng.random() < 0.8 else "second"
        with mb.at((rng.normal(0, 0.015), rng.normal(0, 0.015), z), rot((0, 0, 1), rng.normal(0, 0.06))):
            _prism(mb, key, (0.24, 0.17), (0.29, 0.21), 0, 0.28)
            mb.box("lid" if rng.random() < 0.6 else key, (0, 0, 0.285), (0.61, 0.45, 0.03))
            mb.box("white", (0.275, 0, 0.17), (0.01, 0.12, 0.06))


def crate(mb, rng):
    """Milk crate: bars with gaps."""
    a, b, h = 0.16, 0.165, 0.28
    for z in np.linspace(0.01, h, 6):
        for s in (-1, 1):
            mb.box("main", (0, s * b, z), (2 * a, 0.012, 0.018))
            mb.box("main", (s * a, 0, z), (0.012, 2 * b, 0.018))
    for s in (-1, 1):
        for t in np.linspace(-1, 1, 5):
            mb.box("main", (t * a, s * b, h / 2), (0.02, 0.014, h))
            mb.box("main", (s * a, t * b, h / 2), (0.014, 0.02, h))
    mb.box("main", (0, 0, 0.008), (2 * a, 2 * b, 0.01))


def toolbox(mb, rng):
    w, d, h = rng.uniform(0.35, 0.6), rng.uniform(0.18, 0.3), rng.uniform(0.18, 0.32)
    mb.box("main", (0, 0, h * 0.36), (d, w, h * 0.72))
    mb.box("lid", (0, 0, h * 0.86), (d * 1.03, w * 1.02, h * 0.28))
    for s in (-1, 1):
        mb.box("steel", (d * 0.52, s * w * 0.3, h * 0.7), (0.01, 0.04, 0.05))
    mb.tube("dark", [(0, -w * 0.2, h), (0, -w * 0.18, h + 0.05), (0, w * 0.18, h + 0.05), (0, w * 0.2, h)], 0.012)


def drawers(mb, rng):
    """Rolling tool chest."""
    w, d, h = rng.uniform(0.6, 1.0), rng.uniform(0.4, 0.5), rng.uniform(0.7, 1.0)
    mb.box("main", (0, 0, 0.12 + h / 2), (d, w, h))
    z = 0.15
    while z < h:
        step = rng.uniform(0.08, 0.2)
        mb.box("main", (d / 2 + 0.006, 0, z + step / 2), (0.012, w * 0.94, step - 0.012))
        mb.box("steel", (d / 2 + 0.02, 0, z + step - 0.02), (0.014, w * 0.8, 0.012))
        z += step
    for sx in (-1, 1):
        for sy in (-1, 1):
            mb.cylinder("dark", (sx * d * 0.4, sy * w * 0.42 - 0.015, 0.06), (sx * d * 0.4, sy * w * 0.42 + 0.015, 0.06), 0.06, 16)


def trolley(mb, rng):
    """Platform or shelf cart without a robot: painted or bare metal."""
    hx, hy = rng.uniform(0.3, 0.5), rng.uniform(0.25, 0.4)
    key = "main" if rng.random() < 0.65 else "steel"
    levels = [0.2] if rng.random() < 0.35 else [0.2, rng.uniform(0.5, 0.9)]
    for z in levels:
        mb.box(key, (0, 0, z), (2 * hx, 2 * hy, 0.03))
        for s in (-1, 1):
            mb.box(key, (0, s * hy, z + 0.02), (2 * hx, 0.02, 0.06))
    for sx in (-1, 1):
        for sy in (-1, 1):
            if len(levels) > 1:
                mb.beam(key, (sx * hx * 0.94, sy * hy * 0.94, 0.2), (sx * hx * 0.94, sy * hy * 0.94, levels[1]), 0.035)
            mb.cylinder("dark", (sx * hx * 0.85, sy * hy * 0.85 - 0.016, 0.065), (sx * hx * 0.85, sy * hy * 0.85 + 0.016, 0.065), 0.065, 16)
            mb.beam("steel", (sx * hx * 0.85, sy * hy * 0.85, 0.065), (sx * hx * 0.85, sy * hy * 0.85, 0.19), 0.03)
    mb.tube("steel" if key == "main" else "main", [(-hx, -hy * 0.8, 0.2), (-hx - 0.04, -hy * 0.8, 0.95), (-hx - 0.04, hy * 0.8, 0.95), (-hx, hy * 0.8, 0.2)], 0.015, 8, 8)
    for _ in range(int(rng.integers(0, 4))):
        x, y, z = rng.uniform(-0.6, 0.6) * hx, rng.uniform(-0.6, 0.6) * hy, levels[int(rng.integers(len(levels)))]
        size = rng.uniform(0.08, 0.28, 3)
        mb.box(str(rng.choice(("main", "second", "dark", "white", "lid"))), (x, y, z + 0.015 + size[2] / 2), size)


def mat_(mb, rng):
    """Gym mat, flat, stacked or stood on its edge like a bumper-sized block."""
    if rng.random() < 0.5:
        for i in range(int(rng.integers(1, 5))):
            mb.box("main" if i % 2 == 0 else "second", (rng.normal(0, 0.03), 0, 0.03 + i * 0.055), (0.6, 1.2, 0.05))
    else:
        mb.box("main", (0, 0, 0.3), (0.06, 1.2, 0.6))


def noodle(mb, rng):
    """Loose pool noodles, rolls of tape and battery leads."""
    for _ in range(int(rng.integers(1, 4))):
        y, x, yaw = rng.normal(0, 0.2), rng.normal(0, 0.2), rng.uniform(0, 3.1)
        c, s = math.cos(yaw), math.sin(yaw)
        length = rng.uniform(0.3, 0.8)
        bend = rng.normal(0, 0.08)
        mb.tube(str(rng.choice(("main", "second"))), [(x - c * length, y - s * length, 0.032), (x - s * bend, y + c * bend, 0.032), (x + c * length, y + s * length, 0.032)], 0.032, 14, 8)
    x, y = rng.normal(0, 0.3, 2)
    mb.cylinder("second", (x, y, 0), (x, y, 0.048), 0.055, 20)


def jacket(mb, rng):
    """Crumpled clothing or a bag dropped on the floor."""
    n, m = 22, 14
    a, b, h = rng.uniform(0.18, 0.35), rng.uniform(0.14, 0.26), rng.uniform(0.06, 0.2)
    phase = rng.uniform(0, 6, 4)
    verts, faces = [], []
    for i in range(m + 1):
        t = i / m
        for j in range(n):
            angle = 2 * math.pi * j / n
            r = math.cos(t * math.pi / 2) * (1 + 0.16 * math.sin(3 * angle + phase[0]) + 0.08 * math.sin(7 * angle + phase[1]))
            z = h * math.sin(t * math.pi / 2) * (1 + 0.25 * math.sin(4 * angle + 5 * t + phase[2]) + 0.12 * math.sin(9 * angle + phase[3]))
            verts.append((a * r * math.cos(angle), b * r * math.sin(angle), z))
    for i in range(m):
        for j in range(n):
            faces.append((i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j))
    mb.raw("cloth", verts, faces, smooth=True)


def stool(mb, rng):
    h = rng.uniform(0.3, 0.6)
    mb.cylinder("main", (0, 0, h), (0, 0, h + 0.04), 0.16, 24)
    for k in range(4):
        x, y = math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)
        mb.beam("steel", (0.2 * x, 0.2 * y, 0), (0.1 * x, 0.1 * y, h), 0.02)


THINGS = {bin_: 0.16, tote: 0.17, crate: 0.10, toolbox: 0.12, drawers: 0.08, trolley: 0.15, mat_: 0.06, noodle: 0.05, jacket: 0.08, stool: 0.03}
REACH = {bin_: 0.28, tote: 0.38, crate: 0.24, toolbox: 0.33, drawers: 0.58, trolley: 0.62, mat_: 0.66, noodle: 0.5, jacket: 0.36, stool: 0.22}


def palette(rng):
    def colour(bias):
        family = (RED, BLUE)[int(rng.integers(2))] if rng.random() < bias else PLAIN
        return tuple(c * rng.uniform(0.8, 1.2) for c in family[int(rng.integers(len(family)))])

    def make(key, rgb, rough, **extra):
        return M.solid(f"RND_clutter_{key}_{len(bpy.data.materials)}", rgb, rough, variation=0.3, **extra)

    main = colour(0.8)
    return {
        "main": make("main", main, float(rng.uniform(0.3, 0.75))),
        "cloth": make("cloth", main, 0.9),
        "second": make("second", colour(0.6), 0.5),
        "lid": make("lid", colour(0.35), 0.45),
        "dark": make("dark", (0.015, 0.015, 0.016), 0.6),
        "white": make("white", (0.75, 0.75, 0.73), 0.5),
        "steel": M.aluminium(f"RND_clutter_steel_{len(bpy.data.materials)}", rough=0.35),
    }


def place(rng, col, thing, x, y, yaw, z=0.0):
    mb, colours = MeshBuilder(), palette(rng)
    with mb.at((x, y, z), Matrix.Rotation(yaw, 4, "Z")):
        thing(mb, rng)
    objects = mb.finish("RND_clutter", colours, col, None)
    for key, mat in colours.items():
        if key not in mb.parts:
            bpy.data.materials.remove(mat)
    return objects


def scatter(rng, col, plan, camera, count, near=0.7, far=6.0):
    """`count` things in view on free floor. Returns their names."""
    names, half = [], math.radians(camera["hfov_deg"]) / 2
    kinds, odds = list(THINGS), np.array(list(THINGS.values()))
    for _ in range(count * 6):
        if len(names) == count:
            break
        thing = kinds[int(rng.choice(len(kinds), p=odds / odds.sum()))]
        reach = REACH[thing]
        distance = reach + rng.uniform(near, far)
        bearing = camera["yaw"] + rng.uniform(-1, 1) * half
        x, y = camera["x"] + distance * math.cos(bearing), camera["y"] + distance * math.sin(bearing)
        spot = match.rectangle(x, y, 0, reach * 0.8, reach * 0.8, reach * 0.8)
        if not plan.fits_anywhere(spot):
            continue
        plan.polys.append(spot)
        place(rng, col, thing, x, y, rng.uniform(0, 2 * math.pi))
        names.append(thing.__name__.strip("_"))
    return names
